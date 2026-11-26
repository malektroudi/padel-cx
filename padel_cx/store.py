"""Booking engine for the Padel CX agent.

Pure Python, no LLM involved: the club catalogue lives in ``data/club.json``
and bookings are appended to ``data/bookings.json``. Swap the two ``_read_*``
helpers for real API calls when you connect a club management system.
"""

from __future__ import annotations

import json
import os
import random
import re
import string
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(os.environ.get("PADEL_DATA_DIR") or Path(__file__).resolve().parent.parent / "data")
CLUB_FILE = DATA_DIR / "club.json"
BOOKINGS_FILE = DATA_DIR / "bookings.json"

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


class BookingError(ValueError):
    """Raised for anything the caller can fix by asking the player again."""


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


def read_bookings() -> list[dict[str, Any]]:
    if not BOOKINGS_FILE.exists():
        return []
    with BOOKINGS_FILE.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_bookings(rows: list[dict[str, Any]]) -> None:
    BOOKINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = BOOKINGS_FILE.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False)
    tmp.replace(BOOKINGS_FILE)


def active_bookings() -> list[dict[str, Any]]:
    return [b for b in read_bookings() if b["status"] == "confirmed"]


def new_reference() -> str:
    alphabet = string.ascii_uppercase + string.digits
    existing = {b["reference"] for b in read_bookings()}
    while True:
        ref = "PDL-" + "".join(random.choices(alphabet, k=5))
        if ref not in existing:
            return ref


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


def _overlaps(day: date, start: time, minutes: int, booking: dict[str, Any]) -> bool:
    if booking["date"] != day.isoformat():
        return False
    a0 = datetime.combine(day, start)
    a1 = a0 + timedelta(minutes=minutes)
    b0 = datetime.combine(day, parse_time(booking["start_time"]))
    b1 = b0 + timedelta(minutes=booking["duration_minutes"])
    return a0 < b1 and b0 < a1


def is_past(day: date, start: time) -> bool:
    return datetime.combine(day, start) < datetime.now()


def court_is_free(court_id: str, day: date, start: time, minutes: int) -> bool:
    return not any(
        b["court_id"] == court_id and _overlaps(day, start, minutes, b)
        for b in active_bookings()
        if b.get("court_id")
    )


def coach_is_free(coach_id: str, day: date, start: time, minutes: int) -> bool:
    return not any(
        b["coach_id"] == coach_id and _overlaps(day, start, minutes, b)
        for b in active_bookings()
        if b.get("coach_id")
    )


def coach_works(coach: dict[str, Any], day: date, start: time, minutes: int) -> bool:
    if WEEKDAYS[day.weekday()] not in coach["work_days"]:
        return False
    first, last = (parse_time(t) for t in coach["work_hours"])
    end = (datetime.combine(day, start) + timedelta(minutes=minutes)).time()
    return start >= first and end <= last


def free_courts(day: date, start: time, minutes: int, surface: str = "") -> list[dict[str, Any]]:
    out = []
    for court in courts():
        if surface and court["surface"] != surface.lower():
            continue
        if court_is_free(court["id"], day, start, minutes):
            out.append(court)
    return out


def price_for(court: dict[str, Any], minutes: int) -> float:
    return round(court["price_per_hour"] * minutes / 60, 2)


def clinic_dates(clinic: dict[str, Any], weeks: int = 4) -> list[date]:
    target = WEEKDAYS.index(clinic["weekday"])
    ref = today()
    delta = (target - ref.weekday()) % 7
    first = ref + timedelta(days=delta)
    if is_past(first, parse_time(clinic["start_time"])):
        first += timedelta(days=7)
    return [first + timedelta(days=7 * i) for i in range(weeks)]


def clinic_seats_left(clinic_id: str, day: date) -> int:
    clinic = find_clinic(clinic_id)
    taken = sum(
        b.get("players", 1)
        for b in active_bookings()
        if b.get("clinic_id") == clinic["id"] and b["date"] == day.isoformat()
    )
    return max(clinic["capacity"] - taken, 0)
