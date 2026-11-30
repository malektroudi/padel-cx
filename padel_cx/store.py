"""Booking engine for the Padel CX agent.

The club catalogue (courts, coaches, clinics, prices, FAQ) is data in
``data/club.json``. Bookings live in SQLite, and two invariants are enforced by
the database rather than by the model or by Python checks:

* **No double-booking.** A booking writes one row per 30-minute slot it
  occupies into ``reservations``, which has ``UNIQUE(resource_id, day, slot)``.
  Two concurrent sessions racing for the same court cannot both win: the second
  INSERT raises IntegrityError inside its transaction and the whole booking
  rolls back. A read-then-write check in Python cannot promise this.
* **No duplicate booking on retry.** Every booking carries an ``idem_key``
  derived from its own fields and marked UNIQUE. A voice agent retries - a
  dropped websocket, a repeated tool call - and the retry returns the original
  booking instead of making a second one.

Writers open their transaction with BEGIN IMMEDIATE, so SQLite serialises them
instead of failing late with "database is locked".
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import string
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

DATA_DIR = Path(os.environ.get("PADEL_DATA_DIR") or Path(__file__).resolve().parent.parent / "data")
CLUB_FILE = DATA_DIR / "club.json"
DB_FILE = Path(os.environ.get("PADEL_DB") or DATA_DIR / "padel.db")

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_WEEKDAY_WORDS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
    reference        TEXT PRIMARY KEY,
    idem_key         TEXT UNIQUE,
    kind             TEXT NOT NULL,
    status           TEXT NOT NULL,
    date             TEXT NOT NULL,
    start_time       TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    court_id         TEXT,
    coach_id         TEXT,
    clinic_id        TEXT,
    player_name      TEXT NOT NULL,
    phone            TEXT NOT NULL,
    players          INTEGER NOT NULL,
    level            TEXT,
    price            REAL NOT NULL,
    created_at       TEXT NOT NULL,
    cancelled_at     TEXT,
    charged          INTEGER,
    rescheduled_at   TEXT
);
CREATE TABLE IF NOT EXISTS reservations (
    resource_id TEXT NOT NULL,
    day         TEXT NOT NULL,
    slot        TEXT NOT NULL,
    reference   TEXT NOT NULL REFERENCES bookings(reference) ON DELETE CASCADE,
    PRIMARY KEY (resource_id, day, slot)
);
CREATE INDEX IF NOT EXISTS reservations_by_reference ON reservations(reference);
CREATE INDEX IF NOT EXISTS bookings_by_phone ON bookings(phone);
CREATE INDEX IF NOT EXISTS bookings_by_day ON bookings(date, status);
"""


class BookingError(ValueError):
    """Raised for anything the caller can fix by asking the player again."""


class SlotTaken(Exception):
    """A resource was reserved by someone else while this booking was being written."""


# --------------------------------------------------------------------------- data


@lru_cache(maxsize=1)
def club() -> dict[str, Any]:
    with CLUB_FILE.open(encoding="utf-8") as fh:
        return json.load(fh)


def settings() -> dict[str, Any]:
    return club()["club"]


def courts() -> list[dict[str, Any]]:
    return club()["courts"]


def coaches() -> list[dict[str, Any]]:
    return club()["coaches"]


def clinics() -> list[dict[str, Any]]:
    return club()["clinics"]


def find_court(court_id: str) -> dict[str, Any]:
    for court in courts():
        if court["id"].lower() == court_id.lower() or court["name"].lower() == court_id.lower():
            return court
    raise BookingError(f"Unknown court '{court_id}'. Available: {', '.join(c['id'] for c in courts())}.")


def find_coach(coach_ref: str) -> dict[str, Any]:
    needle = coach_ref.strip().lower()
    for coach in coaches():
        if needle in (coach["id"].lower(), coach["name"].lower()) or needle and needle in coach["name"].lower():
            return coach
    raise BookingError(f"Unknown coach '{coach_ref}'. Coaches: {', '.join(c['name'] for c in coaches())}.")


def find_clinic(clinic_ref: str) -> dict[str, Any]:
    needle = clinic_ref.strip().lower()
    for clinic in clinics():
        if needle == clinic["id"].lower() or needle and needle in clinic["title"].lower():
            return clinic
    raise BookingError(f"Unknown session '{clinic_ref}'. Sessions: {', '.join(c['id'] + ' ' + c['title'] for c in clinics())}.")


# ---------------------------------------------------------------------- database


def connect() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def writing() -> Iterator[sqlite3.Connection]:
    """A serialised write transaction: BEGIN IMMEDIATE, commit, or roll back."""
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    booking = dict(row)
    booking.pop("idem_key", None)
    if booking.get("charged") is not None:
        booking["charged"] = bool(booking["charged"])
    return booking


def get_booking(reference: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        return _row(conn.execute("SELECT * FROM bookings WHERE reference = ?", (reference.strip().upper(),)).fetchone())
    finally:
        conn.close()


def active_bookings() -> list[dict[str, Any]]:
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM bookings WHERE status = 'confirmed' ORDER BY date, start_time").fetchall()
        return [_row(r) for r in rows]
    finally:
        conn.close()


def bookings_for(player_name: str, phone: str) -> list[dict[str, Any]]:
    conn = connect()
    try:
        rows = conn.execute(
            """SELECT * FROM bookings WHERE status = 'confirmed'
                 AND (REPLACE(phone, ' ', '') = REPLACE(?, ' ', '') OR (? != '' AND LOWER(player_name) LIKE ?))
               ORDER BY date, start_time""",
            (phone or "\x00", player_name, f"%{player_name.lower()}%"),
        ).fetchall()
        return [_row(r) for r in rows]
    finally:
        conn.close()


def new_reference(conn: sqlite3.Connection) -> str:
    alphabet = string.ascii_uppercase + string.digits
    while True:
        ref = "PDL-" + "".join(random.choices(alphabet, k=5))
        if conn.execute("SELECT 1 FROM bookings WHERE reference = ?", (ref,)).fetchone() is None:
            return ref


def idem_key(**parts: Any) -> str:
    payload = "|".join(f"{k}={parts[k]}" for k in sorted(parts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------------------- date / time


def today() -> date:
    return date.today()


def parse_date(text: str) -> date:
    """Turn what a player says into a calendar date.

    Accepts ``2026-11-28``, ``28/11``, ``today``, ``tomorrow``, ``saturday``,
    ``next saturday``, ``28 november``.
    """
    raw = (text or "").strip().lower()
    if not raw:
        raise BookingError("I need a date, for example 'tomorrow' or '2026-11-28'.")
    ref = today()

    if raw in {"today", "tonight", "this evening"}:
        return ref
    if raw in {"tomorrow", "tmr"}:
        return ref + timedelta(days=1)
    if raw in {"day after tomorrow", "after tomorrow"}:
        return ref + timedelta(days=2)

    iso = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw)
    if iso:
        return date(int(iso[1]), int(iso[2]), int(iso[3]))

    dmy = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?", raw)
    if dmy:
        day, month = int(dmy[1]), int(dmy[2])
        year = int(dmy[3]) if dmy[3] else ref.year
        year += 2000 if year < 100 else 0
        candidate = date(year, month, day)
        if not dmy[3] and candidate < ref:
            candidate = date(year + 1, month, day)
        return candidate

    worded = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)", raw) or re.fullmatch(r"([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?", raw)
    if worded:
        part_a, part_b = worded.groups()
        day, month_word = (part_a, part_b) if part_a.isdigit() else (part_b, part_a)
        month = _MONTHS.get(month_word)
        if month:
            candidate = date(ref.year, month, int(day))
            return candidate if candidate >= ref else date(ref.year + 1, month, int(day))

    words = raw.replace("this ", "").replace("coming ", "")
    next_week = words.startswith("next ")
    words = words.replace("next ", "").strip()
    if words in _WEEKDAY_WORDS:
        delta = (_WEEKDAY_WORDS[words] - ref.weekday()) % 7
        if delta == 0 or next_week:
            delta += 7 if next_week else 0
        return ref + timedelta(days=delta)

    raise BookingError(f"I could not read the date '{text}'. Try 'tomorrow' or a date like 2026-11-28.")


def parse_time(text: str) -> time:
    """Turn ``19:00``, ``7pm``, ``7.30 pm``, ``19h30`` or ``19`` into a time."""
    raw = (text or "").strip().lower().replace(" ", "")
    if not raw:
        raise BookingError("I need a start time, for example '19:00' or '7pm'.")
    meridiem = None
    if raw.endswith("am") or raw.endswith("pm"):
        meridiem, raw = raw[-2:], raw[:-2]
    raw = raw.rstrip("h")
    match = re.fullmatch(r"(\d{1,2})(?:[:h.](\d{2}))?", raw)
    if not match:
        raise BookingError(f"I could not read the time '{text}'. Try '19:00' or '7pm'.")
    hour, minute = int(match[1]), int(match[2] or 0)
    if meridiem == "pm" and hour < 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise BookingError(f"'{text}' is not a valid time.")
    return time(hour, minute)


def hhmm(value: time) -> str:
    return value.strftime("%H:%M")


def spoken_date(value: date) -> str:
    return value.strftime("%A %d %B")


def check_duration(minutes: int) -> int:
    allowed = settings()["allowed_durations"]
    if minutes not in allowed:
        raise BookingError(f"Court bookings are {', '.join(str(m) for m in allowed)} minutes long.")
    return minutes


def slot_range(day: date, duration_minutes: int) -> list[time]:
    """Every start time that fits inside opening hours on ``day``."""
    step = settings()["slot_step_minutes"]
    opens = parse_time(settings()["open_time"])
    closes = parse_time(settings()["close_time"])
    cursor = datetime.combine(day, opens)
    last = datetime.combine(day, closes) - timedelta(minutes=duration_minutes)
    out: list[time] = []
    while cursor <= last:
        out.append(cursor.time())
        cursor += timedelta(minutes=step)
    return out


def slots_for(start: time, minutes: int) -> list[str]:
    """The 30-minute slot labels a booking occupies, e.g. 19:00 + 90 -> 19:00, 19:30, 20:00."""
    step = settings()["slot_step_minutes"]
    base = datetime.combine(date(2000, 1, 1), start)
    return [hhmm((base + timedelta(minutes=step * i)).time()) for i in range(minutes // step)]


def is_past(day: date, start: time) -> bool:
    return datetime.combine(day, start) < datetime.now()


# ------------------------------------------------------------------ availability


def _scheduled_clinic_slots(day: date) -> dict[str, set[str]]:
    """Court and coach slots the weekly clinic timetable occupies on ``day``."""
    busy: dict[str, set[str]] = {}
    for clinic in clinics():
        if clinic["weekday"] != WEEKDAYS[day.weekday()]:
            continue
        taken = set(slots_for(parse_time(clinic["start_time"]), clinic["duration_minutes"]))
        for resource in (clinic["court_id"], clinic["coach_id"]):
            busy.setdefault(resource, set()).update(taken)
    return busy


def _reserved_slots(day: date, resource_id: str, conn: sqlite3.Connection | None = None) -> set[str]:
    own = conn or connect()
    try:
        rows = own.execute(
            "SELECT slot FROM reservations WHERE day = ? AND resource_id = ?", (day.isoformat(), resource_id)
        ).fetchall()
        return {r["slot"] for r in rows}
    finally:
        if conn is None:
            own.close()


def resource_is_free(resource_id: str, day: date, start: time, minutes: int,
                     conn: sqlite3.Connection | None = None, ignore_reference: str = "") -> bool:
    wanted = set(slots_for(start, minutes))
    own = conn or connect()
    try:
        rows = own.execute(
            "SELECT slot FROM reservations WHERE day = ? AND resource_id = ? AND reference != ?",
            (day.isoformat(), resource_id, ignore_reference),
        ).fetchall()
        if wanted & {r["slot"] for r in rows}:
            return False
    finally:
        if conn is None:
            own.close()
    return not (wanted & _scheduled_clinic_slots(day).get(resource_id, set()))


def court_is_free(court_id: str, day: date, start: time, minutes: int) -> bool:
    return resource_is_free(court_id, day, start, minutes)


def coach_is_free(coach_id: str, day: date, start: time, minutes: int) -> bool:
    return resource_is_free(coach_id, day, start, minutes)


def coach_works(coach: dict[str, Any], day: date, start: time, minutes: int) -> bool:
    if WEEKDAYS[day.weekday()] not in coach["work_days"]:
        return False
    first, last = (parse_time(t) for t in coach["work_hours"])
    end = (datetime.combine(day, start) + timedelta(minutes=minutes)).time()
    return start >= first and end <= last


def free_courts(day: date, start: time, minutes: int, surface: str = "") -> list[dict[str, Any]]:
    conn = connect()
    try:
        return [
            court for court in courts()
            if (not surface or court["surface"] == surface.lower())
            and resource_is_free(court["id"], day, start, minutes, conn)
        ]
    finally:
        conn.close()


def price_for(court: dict[str, Any], minutes: int) -> float:
    return round(court["price_per_hour"] * minutes / 60, 2)


def cheapest_free_court(day: date, start: time, minutes: int,
                        surface: str = "") -> dict[str, Any] | None:
    """The court the club gives a player who does not ask for one.

    Both the quote the player agrees to and the booking that gets written have
    to mean the same court. When they came from two copies of "cheapest free
    court", a court freed or taken between the two calls would quote one price
    and charge another, so both ask this.

    None when nothing is free at that hour; the caller decides what to say.
    """
    free = free_courts(day, start, minutes, surface)
    return min(free, key=lambda c: c["price_per_hour"]) if free else None


def clinic_dates(clinic: dict[str, Any], weeks: int = 4) -> list[date]:
    target = WEEKDAYS.index(clinic["weekday"])
    ref = today()
    delta = (target - ref.weekday()) % 7
    first = ref + timedelta(days=delta)
    if is_past(first, parse_time(clinic["start_time"])):
        first += timedelta(days=7)
    return [first + timedelta(days=7 * i) for i in range(weeks)]


def clinic_seats_left(clinic_id: str, day: date, conn: sqlite3.Connection | None = None) -> int:
    clinic = find_clinic(clinic_id)
    own = conn or connect()
    try:
        taken = own.execute(
            """SELECT COALESCE(SUM(players), 0) AS n FROM bookings
                WHERE clinic_id = ? AND date = ? AND status = 'confirmed'""",
            (clinic["id"], day.isoformat()),
        ).fetchone()["n"]
    finally:
        if conn is None:
            own.close()
    return max(clinic["capacity"] - taken, 0)


# ----------------------------------------------------------------------- writes


def _insert(conn: sqlite3.Connection, booking: dict[str, Any], key: str, resources: list[str]) -> dict[str, Any]:
    """Insert a booking and its slot reservations, or raise SlotTaken."""
    columns = ", ".join(booking)
    conn.execute(
        f"INSERT INTO bookings (idem_key, {columns}) VALUES (?, {', '.join('?' * len(booking))})",
        (key, *booking.values()),
    )
    day = booking["date"]
    for resource_id in resources:
        for slot in slots_for(parse_time(booking["start_time"]), booking["duration_minutes"]):
            try:
                conn.execute(
                    "INSERT INTO reservations (resource_id, day, slot, reference) VALUES (?, ?, ?, ?)",
                    (resource_id, day, slot, booking["reference"]),
                )
            except sqlite3.IntegrityError as exc:  # another session won this slot
                raise SlotTaken(f"{resource_id} at {slot}") from exc
    return _row(conn.execute("SELECT * FROM bookings WHERE reference = ?", (booking["reference"],)).fetchone())


def create_booking(fields: dict[str, Any], resources: list[str]) -> tuple[str, dict[str, Any]]:
    """Write a booking.

    Returns ``("created", booking)``, ``("duplicate", booking)`` when the same
    request was already written (idempotent retry), or raises SlotTaken.
    """
    key = idem_key(
        kind=fields["kind"], date=fields["date"], start=fields["start_time"],
        minutes=fields["duration_minutes"], court=fields.get("court_id"),
        coach=fields.get("coach_id"), clinic=fields.get("clinic_id"),
        phone=fields["phone"].replace(" ", ""), players=fields["players"],
    )
    with writing() as conn:
        existing = conn.execute(
            "SELECT * FROM bookings WHERE idem_key = ? AND status = 'confirmed'", (key,)
        ).fetchone()
        if existing is not None:
            return "duplicate", _row(existing)
        if fields.get("clinic_id"):
            # Capacity is checked inside the write transaction, so two players
            # cannot take the same last seat.
            left = clinic_seats_left(fields["clinic_id"], parse_date(fields["date"]), conn)
            if left < fields["players"]:
                return "full", {"seats_left": left}
        fields = {"reference": new_reference(conn), **fields}
        return "created", _insert(conn, fields, key, resources)


def cancellation_is_late(booking: dict[str, Any]) -> bool:
    """True when cancelling this booking falls inside the charged window.

    One definition, used both by the cancellation itself and by the sentence
    the player hears before they agree to it - so the warning and the charge
    can never disagree.
    """
    starts_at = datetime.combine(parse_date(booking["date"]), parse_time(booking["start_time"]))
    return starts_at - datetime.now() < timedelta(hours=settings()["cancellation_hours"])


def cancel_booking_row(reference: str) -> dict[str, Any]:
    """Cancel, free the slots, and release the idempotency key for a future rebooking."""
    with writing() as conn:
        row = conn.execute("SELECT * FROM bookings WHERE reference = ?", (reference.strip().upper(),)).fetchone()
        if row is None:
            raise BookingError(f"No booking found with reference {reference.strip().upper()}.")
        if row["status"] != "confirmed":
            raise BookingError(f"{row['reference']} is already {row['status']}.")
        late = cancellation_is_late(dict(row))
        conn.execute(
            """UPDATE bookings SET status = 'cancelled', cancelled_at = ?, charged = ?, idem_key = NULL
                WHERE reference = ?""",
            (datetime.now().isoformat(timespec="seconds"), int(late), row["reference"]),
        )
        conn.execute("DELETE FROM reservations WHERE reference = ?", (row["reference"],))
        return _row(conn.execute("SELECT * FROM bookings WHERE reference = ?", (row["reference"],)).fetchone())


def move_booking(reference: str, day: date, start: time, court_id: str) -> dict[str, Any]:
    """Move a booking to a new slot, re-reserving atomically."""
    with writing() as conn:
        row = conn.execute("SELECT * FROM bookings WHERE reference = ?", (reference.strip().upper(),)).fetchone()
        booking = dict(row)
        conn.execute("DELETE FROM reservations WHERE reference = ?", (booking["reference"],))
        resources = [court_id] + ([booking["coach_id"]] if booking["coach_id"] else [])
        for resource_id in resources:
            for slot in slots_for(start, booking["duration_minutes"]):
                try:
                    conn.execute(
                        "INSERT INTO reservations (resource_id, day, slot, reference) VALUES (?, ?, ?, ?)",
                        (resource_id, day.isoformat(), slot, booking["reference"]),
                    )
                except sqlite3.IntegrityError as exc:
                    raise SlotTaken(f"{resource_id} at {slot}") from exc
        conn.execute(
            "UPDATE bookings SET date = ?, start_time = ?, court_id = ?, rescheduled_at = ? WHERE reference = ?",
            (day.isoformat(), hhmm(start), court_id, datetime.now().isoformat(timespec="seconds"), booking["reference"]),
        )
        return _row(conn.execute("SELECT * FROM bookings WHERE reference = ?", (booking["reference"],)).fetchone())
