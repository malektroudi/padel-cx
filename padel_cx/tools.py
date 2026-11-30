"""Tools the padel concierge calls.

Every tool returns a dict with a ``status`` key plus a short ``summary`` the
model can read out loud. No tool ever raises: a problem comes back as
``status: "error"`` with a message the agent can say to the player.

Note on signatures: no parameter has a default value, because the Gemini
function-calling schema does not carry defaults. Pass "" for a string you do
not know yet and 0 for an unknown number - each docstring says so.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from google.adk.tools import ToolContext

from . import store
from .store import BookingError


def _ok(summary: str, **extra: Any) -> dict[str, Any]:
    return {"status": "success", "summary": summary, **extra}


def _err(message: str) -> dict[str, Any]:
    return {"status": "error", "summary": message}


def _remember(tool_context: ToolContext | None, name: str, phone: str) -> None:
    if tool_context is None:
        return
    if name:
        tool_context.state["player_name"] = name
    if phone:
        tool_context.state["phone"] = phone


def _money(amount: float) -> str:
    return f"{amount:g} {store.settings()['currency']}"


# ----------------------------------------------------------------- club & people


def get_club_info(topic: str) -> dict[str, Any]:
    """Answer a question about the club: hours, prices, rules, rental, policy.

    Args:
        topic: what the player asked about, e.g. "opening hours", "rackets",
            "cancellation", "parking". Pass "" for a general overview.
    """
    info = store.settings()
    overview = (
        f"{info['name']}, {info['address']}. Open daily {info['open_time']}-{info['close_time']}, "
        f"phone {info['phone']}. {len(store.courts())} courts, {len(store.coaches())} coaches."
    )
    words = [w for w in topic.lower().split() if len(w) > 3]
    hits = [
        entry for entry in store.club()["faq"]
        if any(w in entry["q"] or w in entry["a"].lower() for w in words)
    ]
    return _ok(
        overview if not hits else " ".join(h["a"] for h in hits[:2]),
        club=info,
        matched_topics=[h["q"] for h in hits],
        all_topics=[entry["q"] for entry in store.club()["faq"]],
    )


def list_coaches(level: str) -> dict[str, Any]:
    """List the coaches, optionally only those who teach a given level.

    Args:
        level: "beginner", "intermediate", "advanced", "competition", or "" for all.
    """
    rows = [
        {
            "coach_id": c["id"],
            "name": c["name"],
            "levels": c["levels"],
            "languages": c["languages"],
            "price_per_hour": c["price_per_hour"],
            "works": f"{', '.join(c['work_days'])} {c['work_hours'][0]}-{c['work_hours'][1]}",
        }
        for c in store.coaches()
        if not level or level.lower() in c["levels"]
    ]
    if not rows:
        return _err(f"No coach is listed for level '{level}'. Levels are beginner, intermediate, advanced and competition.")
    said = "; ".join(f"{r['name']} at {_money(r['price_per_hour'])} per hour" for r in rows)
    return _ok(f"Coaches: {said}.", coaches=rows)


def list_group_sessions(level: str) -> dict[str, Any]:
    """List the recurring group trainings (clinics) with their next dates and free seats.

    Args:
        level: filter by level, or "" for every session.
    """
    rows = []
    for clinic in store.clinics():
        if level and level.lower() != clinic["level"]:
            continue
        coach = store.find_coach(clinic["coach_id"])
        rows.append({
            "session_id": clinic["id"],
            "title": clinic["title"],
            "level": clinic["level"],
            "coach": coach["name"],
            "weekly": f"{clinic['weekday']} {clinic['start_time']}",
            "duration_minutes": clinic["duration_minutes"],
            "price_per_player": clinic["price_per_player"],
            "next_dates": [
                {"date": d.isoformat(), "spoken_date": store.spoken_date(d), "seats_left": store.clinic_seats_left(clinic["id"], d)}
                for d in store.clinic_dates(clinic)[:3]
            ],
        })
    if not rows:
        return _err(f"No group session matches level '{level}'. Try beginner, intermediate or advanced.")
    said = "; ".join(f"{r['title']} on {r['weekly']} with {r['coach']}, {_money(r['price_per_player'])} per player" for r in rows)
    return _ok(f"Group trainings: {said}.", sessions=rows)


# ------------------------------------------------------------------ court booking


def check_court_availability(date_text: str, time_text: str, duration_minutes: int, surface: str) -> dict[str, Any]:
    """Check which courts are free, and offer nearby start times if that slot is taken.

    Args:
        date_text: "today", "tomorrow", "saturday" or "2026-11-28".
        time_text: wanted start time, e.g. "19:00" or "7pm". Pass "" to see the
            whole day.
        duration_minutes: 60, 90 or 120. Pass 0 for the default 90 minutes.
        surface: "indoor", "outdoor" or "" for both.
    """
    try:
        day = store.parse_date(date_text)
        minutes = store.check_duration(duration_minutes or 90)
        if surface and surface.lower() not in {"indoor", "outdoor"}:
            return _err("Surface must be indoor, outdoor, or left empty.")

        if not time_text:
            open_slots = [
                {"start_time": store.hhmm(s), "courts_free": len(store.free_courts(day, s, minutes, surface))}
                for s in store.slot_range(day, minutes)
                if not store.is_past(day, s) and store.free_courts(day, s, minutes, surface)
            ]
            if not open_slots:
                return _err(f"Nothing left on {store.spoken_date(day)} for a {minutes}-minute slot.")
            first = ", ".join(s["start_time"] for s in open_slots[:6])
            return _ok(
                f"{len(open_slots)} start times free on {store.spoken_date(day)}, including {first}.",
                date=day.isoformat(), duration_minutes=minutes, open_slots=open_slots,
            )

        start = store.parse_time(time_text)
        if store.is_past(day, start):
            return _err(f"{store.spoken_date(day)} at {store.hhmm(start)} is already in the past.")
        if start not in store.slot_range(day, minutes):
            return _err(
                f"A {minutes}-minute booking cannot start at {store.hhmm(start)}; "
                f"the club runs {store.settings()['open_time']} to {store.settings()['close_time']}."
            )

        available = store.free_courts(day, start, minutes, surface)
        if available:
            rows = [
                {"court_id": c["id"], "name": c["name"], "surface": c["surface"], "price": store.price_for(c, minutes)}
                for c in available
            ]
            cheapest = min(rows, key=lambda r: r["price"])
            return _ok(
                f"{len(rows)} courts free on {store.spoken_date(day)} at {store.hhmm(start)}, "
                f"from {_money(cheapest['price'])} for {minutes} minutes ({cheapest['name']}).",
                date=day.isoformat(), start_time=store.hhmm(start), duration_minutes=minutes, courts=rows,
            )

        alternatives = []
        for offset in (30, -30, 60, -60, 90, -90, 120, -120):
            moved = (datetime.combine(day, start) + timedelta(minutes=offset)).time()
            if moved in store.slot_range(day, minutes) and not store.is_past(day, moved) and store.free_courts(day, moved, minutes, surface):
                alternatives.append(store.hhmm(moved))
        said = f"All courts are taken on {store.spoken_date(day)} at {store.hhmm(start)}."
        if alternatives:
            said += f" Closest free start times: {', '.join(alternatives[:3])}."
        return {"status": "unavailable", "summary": said, "date": day.isoformat(),
                "requested_time": store.hhmm(start), "alternative_times": alternatives[:5]}
    except BookingError as exc:
        return _err(str(exc))


def book_court(date_text: str, time_text: str, duration_minutes: int, court_id: str,
               player_name: str, phone: str, players: int,
               tool_context: ToolContext) -> dict[str, Any]:
    """Confirm a court booking. Only call this once the player has agreed to the slot.

    Args:
        date_text: "tomorrow", "saturday", "2026-11-28".
        time_text: start time, e.g. "19:00".
        duration_minutes: 60, 90 or 120. Pass 0 for 90.
        court_id: a court id from check_court_availability, e.g. "C3". Pass ""
            to let the club assign the cheapest free court.
        player_name: who the booking is for - always ask for this.
        phone: contact number - always ask for this.
        players: how many players, 1 to 4. Pass 0 if not stated.
    """
    try:
        if not player_name or not phone:
            return _err("I still need the name and phone number for the booking.")
        day = store.parse_date(date_text)
        start = store.parse_time(time_text)
        minutes = store.check_duration(duration_minutes or 90)
        if store.is_past(day, start):
            return _err("That start time is in the past.")
        if start not in store.slot_range(day, minutes):
            return _err(f"{store.hhmm(start)} does not fit inside opening hours for {minutes} minutes.")

        if court_id:
            court = store.find_court(court_id)
            if not store.court_is_free(court["id"], day, start, minutes):
                return {"status": "unavailable", "summary": f"{court['name']} was just taken for that slot."}
        else:
            free = store.free_courts(day, start, minutes, "")
            if not free:
                return {"status": "unavailable", "summary": f"No court is free on {store.spoken_date(day)} at {store.hhmm(start)}."}
            court = min(free, key=lambda c: c["price_per_hour"])

        price = store.price_for(court, minutes)
        fields = {
            "kind": "court", "status": "confirmed", "date": day.isoformat(),
            "start_time": store.hhmm(start), "duration_minutes": minutes,
            "court_id": court["id"], "coach_id": None, "clinic_id": None,
            "player_name": player_name, "phone": phone, "players": players or 4,
            "level": None, "price": price,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            outcome, booking = store.create_booking(fields, [court["id"]])
        except store.SlotTaken:
            return {"status": "unavailable",
                    "summary": f"{court['name']} was taken a second before I wrote the booking. Shall I look for another court?"}
        _remember(tool_context, player_name, phone)
        if outcome == "duplicate":
            return _ok(f"That booking already exists - {court['name']} on {store.spoken_date(day)} at "
                       f"{store.hhmm(start)}, reference {booking['reference']}. Nothing was booked twice.",
                       booking=booking, duplicate=True)
        return _ok(
            f"Booked: {court['name']} on {store.spoken_date(day)} at {store.hhmm(start)} for {minutes} minutes, "
            f"{_money(price)}, reference {booking['reference']}.",
            booking=booking,
        )
    except BookingError as exc:
        return _err(str(exc))



# --------------------------------------------------------------- training booking


def check_coach_availability(date_text: str, coach_name: str, duration_minutes: int) -> dict[str, Any]:
    """List the free start times of one coach (or of every coach) on a date.

    Args:
        date_text: "tomorrow", "saturday", "2026-11-28".
        coach_name: coach name or id, or "" to check all coaches.
        duration_minutes: 60, 90 or 120. Pass 0 for 60.
    """
    try:
        day = store.parse_date(date_text)
        minutes = store.check_duration(duration_minutes or 60)
        wanted = [store.find_coach(coach_name)] if coach_name else store.coaches()
        rows = []
        for coach in wanted:
            slots = [
                store.hhmm(s) for s in store.slot_range(day, minutes)
                if not store.is_past(day, s)
                and store.coach_works(coach, day, s, minutes)
                and store.coach_is_free(coach["id"], day, s, minutes)
                and store.free_courts(day, s, minutes, "")
            ]
            rows.append({
                "coach_id": coach["id"], "name": coach["name"],
                "price": round(coach["price_per_hour"] * minutes / 60, 2),
                "free_start_times": slots,
            })
        offered = [r for r in rows if r["free_start_times"]]
        if not offered:
            return {"status": "unavailable",
                    "summary": f"No coach has a free {minutes}-minute slot on {store.spoken_date(day)}.",
                    "coaches": rows}
        said = "; ".join(f"{r['name']} at {', '.join(r['free_start_times'][:4])}" for r in offered)
        return _ok(f"On {store.spoken_date(day)}: {said}.", date=day.isoformat(),
                   duration_minutes=minutes, coaches=offered)
    except BookingError as exc:
        return _err(str(exc))


def book_private_training(date_text: str, time_text: str, duration_minutes: int, coach_name: str,
                          player_name: str, phone: str, level: str, players: int,
                          tool_context: ToolContext) -> dict[str, Any]:
    """Confirm a private lesson with a coach. A court is reserved automatically.

    Args:
        date_text: "tomorrow", "saturday", "2026-11-28".
        time_text: start time, e.g. "18:00".
        duration_minutes: 60, 90 or 120. Pass 0 for 60.
        coach_name: coach name or id from check_coach_availability.
        player_name: who the lesson is for - always ask.
        phone: contact number - always ask.
        level: "beginner", "intermediate", "advanced", "competition" or "".
        players: 1 to 4 players sharing the lesson. Pass 0 for 1.
    """
    try:
        if not player_name or not phone:
            return _err("I still need the name and phone number for the lesson.")
        day = store.parse_date(date_text)
        start = store.parse_time(time_text)
        minutes = store.check_duration(duration_minutes or 60)
        coach = store.find_coach(coach_name)
        if store.is_past(day, start):
            return _err("That start time is in the past.")
        if not store.coach_works(coach, day, start, minutes):
            return {"status": "unavailable",
                    "summary": f"{coach['name']} works {', '.join(coach['work_days'])} "
                               f"{coach['work_hours'][0]} to {coach['work_hours'][1]}, so that slot is outside their hours."}
        if not store.coach_is_free(coach["id"], day, start, minutes):
            return {"status": "unavailable", "summary": f"{coach['name']} is already booked then."}
        if level and level.lower() not in coach["levels"]:
            return _err(f"{coach['name']} coaches {', '.join(coach['levels'])} players. Shall I suggest another coach?")
        free = store.free_courts(day, start, minutes, "")
        if not free:
            return {"status": "unavailable", "summary": "No court is free at that time, so the lesson cannot be held."}
        court = min(free, key=lambda c: c["price_per_hour"])

        price = round(coach["price_per_hour"] * minutes / 60 + store.price_for(court, minutes), 2)
        fields = {
            "kind": "private_training", "status": "confirmed", "date": day.isoformat(),
            "start_time": store.hhmm(start), "duration_minutes": minutes,
            "court_id": court["id"], "coach_id": coach["id"], "clinic_id": None,
            "player_name": player_name, "phone": phone, "players": players or 1,
            "level": level.lower() or None, "price": price,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            outcome, booking = store.create_booking(fields, [court["id"], coach["id"]])
        except store.SlotTaken:
            return {"status": "unavailable",
                    "summary": f"{coach['name']} or the court was taken a second before I wrote it. Shall I try another time?"}
        _remember(tool_context, player_name, phone)
        if outcome == "duplicate":
            return _ok(f"That lesson is already booked - {coach['name']} on {store.spoken_date(day)} at "
                       f"{store.hhmm(start)}, reference {booking['reference']}.", booking=booking, duplicate=True)
        return _ok(
            f"Booked: {minutes}-minute lesson with {coach['name']} on {store.spoken_date(day)} at {store.hhmm(start)} "
            f"on {court['name']}, {_money(price)} including the court, reference {booking['reference']}.",
            booking=booking,
        )
    except BookingError as exc:
        return _err(str(exc))


def book_group_session(session_id: str, date_text: str, player_name: str, phone: str,
                       players: int, tool_context: ToolContext) -> dict[str, Any]:
    """Reserve seats in a recurring group training (clinic).

    Args:
        session_id: id or title from list_group_sessions, e.g. "CL2".
        date_text: which occurrence, e.g. "saturday" or "2026-11-28".
        player_name: who the seats are for - always ask.
        phone: contact number - always ask.
        players: how many seats. Pass 0 for 1.
    """
    try:
        if not player_name or not phone:
            return _err("I still need the name and phone number to hold the seats.")
        clinic = store.find_clinic(session_id)
        day = store.parse_date(date_text)
        seats = players or 1
        if store.WEEKDAYS[day.weekday()] != clinic["weekday"]:
            upcoming = [store.spoken_date(d) for d in store.clinic_dates(clinic)[:3]]
            return _err(f"{clinic['title']} runs on {clinic['weekday']}. Next dates: {', '.join(upcoming)}.")
        start = store.parse_time(clinic["start_time"])
        if store.is_past(day, start):
            return _err("That session has already started.")

        coach = store.find_coach(clinic["coach_id"])
        price = round(clinic["price_per_player"] * seats, 2)
        fields = {
            "kind": "group_training", "status": "confirmed", "date": day.isoformat(),
            "start_time": clinic["start_time"], "duration_minutes": clinic["duration_minutes"],
            "court_id": clinic["court_id"], "coach_id": clinic["coach_id"], "clinic_id": clinic["id"],
            "player_name": player_name, "phone": phone, "players": seats,
            "level": clinic["level"], "price": price,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        # The clinic timetable already reserves the court and the coach, so the
        # booking holds seats only; capacity is checked inside the transaction.
        outcome, booking = store.create_booking(fields, [])
        if outcome == "full":
            left = booking["seats_left"]
            return {"status": "unavailable",
                    "summary": (f"Only {left} seat(s) left in {clinic['title']} on {store.spoken_date(day)}."
                                if left else f"{clinic['title']} on {store.spoken_date(day)} is full."),
                    "seats_left": left}
        _remember(tool_context, player_name, phone)
        left = store.clinic_seats_left(clinic["id"], day)
        if outcome == "duplicate":
            return _ok(f"Those seats are already held - {clinic['title']} on {store.spoken_date(day)}, "
                       f"reference {booking['reference']}.", booking=booking, duplicate=True)
        return _ok(
            f"Booked: {seats} seat(s) in {clinic['title']} with {coach['name']} on {store.spoken_date(day)} "
            f"at {clinic['start_time']}, {_money(price)}, reference {booking['reference']}.",
            booking=booking, seats_left=left,
        )
    except BookingError as exc:
        return _err(str(exc))



# ------------------------------------------------------------- manage a booking


def _describe(booking: dict[str, Any]) -> str:
    what = {"court": "court booking", "private_training": "private lesson", "group_training": "group training"}[booking["kind"]]
    day = store.spoken_date(store.parse_date(booking["date"]))
    extra = ""
    if booking.get("coach_id"):
        extra = f" with {store.find_coach(booking['coach_id'])['name']}"
    if booking.get("clinic_id"):
        extra = f" ({store.find_clinic(booking['clinic_id'])['title']})" + extra
    return (f"{booking['reference']}: {what}{extra} on {day} at {booking['start_time']}, "
            f"{booking['duration_minutes']} minutes, {store.find_court(booking['court_id'])['name']}, "
            f"{_money(booking['price'])} [{booking['status']}]")


def list_bookings(player_name: str, phone: str, tool_context: ToolContext) -> dict[str, Any]:
    """Look up the player's upcoming bookings by name or phone number.

    Args:
        player_name: the name on the booking, or "" to use the phone number.
        phone: the phone number on the booking, or "" to use the name.
    """
    name = player_name or (tool_context.state.get("player_name", "") if tool_context else "")
    number = phone or (tool_context.state.get("phone", "") if tool_context else "")
    if not name and not number:
        return _err("I need the name or the phone number on the booking.")
    rows = [
        b for b in store.bookings_for(name, number)
        if not store.is_past(store.parse_date(b["date"]), store.parse_time(b["start_time"]))
    ]
    if not rows:
        return _ok("No upcoming bookings found under that name or number.", bookings=[])
    return _ok(" | ".join(_describe(b) for b in rows), bookings=rows)


def cancel_booking(reference: str, tool_context: ToolContext) -> dict[str, Any]:
    """Cancel a booking by its reference. Read the booking back and get a clear yes first.

    Args:
        reference: the booking's reference, as list_bookings or the booking
            itself reported it. Never make one up.
    """
    try:
        booking = store.cancel_booking_row(reference)
        hours = store.settings()["cancellation_hours"]
        note = (f" It is inside the {hours}-hour window, so it is charged in full."
                if booking["charged"] else " It is outside the cancellation window, so there is no charge.")
        return _ok(f"Cancelled {booking['reference']}.{note}", booking=booking)
    except BookingError as exc:
        return _err(str(exc))


def reschedule_booking(reference: str, date_text: str, time_text: str, tool_context: ToolContext) -> dict[str, Any]:
    """Move a court booking or private lesson to a new date and time.

    Args:
        reference: booking reference such as "PDL-7K2QX".
        date_text: the new date, or "" to keep the same date.
        time_text: the new start time, or "" to keep the same time.
    """
    try:
        wanted = reference.strip().upper()
        booking = store.get_booking(wanted)
        if booking is None:
            return _err(f"No booking found with reference {wanted}.")
        if booking["status"] != "confirmed":
            return _err(f"{wanted} is {booking['status']} and cannot be moved.")
        if booking["kind"] == "group_training":
            return _err("Group trainings run on a fixed weekly slot. I can cancel this one and book another date instead.")

        day = store.parse_date(date_text) if date_text else store.parse_date(booking["date"])
        start = store.parse_time(time_text) if time_text else store.parse_time(booking["start_time"])
        minutes = booking["duration_minutes"]
        if store.is_past(day, start):
            return _err("That new start time is in the past.")
        if start not in store.slot_range(day, minutes):
            return _err(f"{store.hhmm(start)} does not fit inside opening hours for {minutes} minutes.")

        if booking["coach_id"]:
            coach = store.find_coach(booking["coach_id"])
            if not store.coach_works(coach, day, start, minutes) or not store.resource_is_free(
                    coach["id"], day, start, minutes, ignore_reference=wanted):
                return {"status": "unavailable",
                        "summary": f"{coach['name']} is not available on {store.spoken_date(day)} at {store.hhmm(start)}."}

        court_id = booking["court_id"]
        if not store.resource_is_free(court_id, day, start, minutes, ignore_reference=wanted):
            spare = [c for c in store.courts()
                     if c["id"] != court_id
                     and store.resource_is_free(c["id"], day, start, minutes, ignore_reference=wanted)]
            if not spare:
                return {"status": "unavailable",
                        "summary": f"No court is free on {store.spoken_date(day)} at {store.hhmm(start)}."}
            court_id = min(spare, key=lambda c: c["price_per_hour"])["id"]

        try:
            moved = store.move_booking(wanted, day, start, court_id)
        except store.SlotTaken:
            return {"status": "unavailable", "summary": "That slot was taken while I was moving the booking. Shall I try another time?"}
        return _ok(f"Moved {wanted} to {store.spoken_date(day)} at {store.hhmm(start)} on "
                   f"{store.find_court(moved['court_id'])['name']}.", booking=moved)
    except BookingError as exc:
        return _err(str(exc))


ALL_TOOLS = [
    get_club_info,
    list_coaches,
    list_group_sessions,
    check_court_availability,
    book_court,
    check_coach_availability,
    book_private_training,
    book_group_session,
    list_bookings,
    cancel_booking,
    reschedule_booking,
]
