"""End-to-end test of the booking engine and the tools - no API key, no LLM.

Run it:  .venv/Scripts/python.exe tests/test_booking_flow.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SANDBOX = Path(tempfile.mkdtemp(prefix="padel-test-"))
shutil.copy(ROOT / "data" / "club.json", SANDBOX / "club.json")
os.environ["PADEL_DATA_DIR"] = str(SANDBOX)
sys.path.insert(0, str(ROOT))

from padel_cx import store, tools  # noqa: E402

CHECKS: list[tuple[bool, str]] = []


def check(condition: bool, label: str) -> None:
    CHECKS.append((bool(condition), label))
    print(f"{'PASS' if condition else 'FAIL'}  {label}")


class FakeContext:
    """Stand-in for ToolContext: the tools only touch .state."""

    def __init__(self) -> None:
        self.state: dict[str, object] = {}


def main() -> int:
    ctx = FakeContext()
    day = "tomorrow"

    # A recurring clinic sits on a different court each weekday, so naming an
    # hour here makes the suite pass on a Thursday and fail on a Tuesday. Ask
    # the club for a slot where every indoor court is free instead.
    when = store.parse_date(day)
    indoor = [c for c in store.courts() if c["surface"] == "indoor"]
    slot = next(s for s in store.slot_range(when, 90)
                if not store.is_past(when, s)
                and len(store.free_courts(when, s, 90, "indoor")) == len(indoor))
    hour = store.hhmm(slot)
    half_past = (datetime.combine(when, slot) + timedelta(minutes=30)).strftime("%H:%M")

    info = tools.get_club_info("cancellation policy")
    check("12 hours" in info["summary"], "club info answers the cancellation policy")

    free = tools.check_court_availability(day, hour, 90, "indoor")
    check(free["status"] == "success" and len(free["courts"]) == len(indoor),
          f"every indoor court is free tomorrow at {hour}")

    first = tools.book_court(day, hour, 90, "C1", "Malek", "+21698111222", 4, ctx)
    check(first["status"] == "success", "court booking confirmed")
    check(first["booking"]["price"] == 60, "90 minutes on a 40/hour court costs 60")
    check(ctx.state.get("player_name") == "Malek", "caller name remembered in session state")
    reference = first["booking"]["reference"]

    again = tools.book_court(day, half_past, 90, "C1", "Other", "+216999", 4, ctx)
    check(again["status"] == "unavailable", "overlapping booking on the same court is refused")

    moved = tools.reschedule_booking(reference, day, "21:00", ctx)
    check(moved["status"] == "success" and moved["booking"]["start_time"] == "21:00", "booking moved to 21:00")

    retry = tools.book_court(day, hour, 90, "C1", "Other", "+216999", 4, ctx)
    check(retry["status"] == "success", "the freed 19:00 slot can be booked again")

    bad_time = tools.book_court(day, "22:30", 90, "C1", "Malek", "+21698111222", 4, ctx)
    check(bad_time["status"] == "error", "a slot that runs past closing time is refused")

    past = tools.check_court_availability("2020-01-01", "19:00", 90, "")
    check(past["status"] == "error", "a date in the past is refused")

    bad_duration = tools.check_court_availability(day, hour, 45, "")
    check(bad_duration["status"] == "error", "45 minutes is not a bookable duration")

    coaches = tools.list_coaches("competition")
    check(len(coaches["coaches"]) == 1 and coaches["coaches"][0]["name"].startswith("Diego"), "only one competition coach")

    slots = tools.check_coach_availability(day, "Diego", 60)
    check(slots["status"] in {"success", "unavailable"}, "coach availability resolves")

    saturday = store.spoken_date(store.parse_date("saturday"))
    lesson = tools.book_private_training("saturday", "11:00", 60, "Ines", "Malek", "+21698111222", "intermediate", 1, ctx)
    check(lesson["status"] == "success", f"private lesson booked on {saturday}")
    check(lesson["booking"]["price"] == 90 + 30, "lesson price = coach 90 + cheapest court 30")

    clash = tools.book_private_training("saturday", "11:30", 60, "Ines", "X", "+216000", "", 1, ctx)
    check(clash["status"] == "unavailable", "the same coach cannot take two overlapping lessons")

    off_hours = tools.book_private_training("saturday", "08:00", 60, "Ines", "X", "+216000", "", 1, ctx)
    check(off_hours["status"] == "unavailable", "a lesson outside the coach's hours is refused")

    wrong_level = tools.book_private_training("saturday", "15:00", 60, "Diego", "X", "+216000", "beginner", 1, ctx)
    check(wrong_level["status"] == "error", "a beginner is not booked with the competition-only coach")

    sessions = tools.list_group_sessions("beginner")
    check(len(sessions["sessions"]) == 2, "two beginner group sessions listed")

    seats = tools.book_group_session("CL1", "saturday", "Malek", "+21698111222", 2, ctx)
    check(seats["status"] == "success" and seats["seats_left"] == 6, "two of eight seats taken in the bootcamp")

    wrong_day = tools.book_group_session("CL1", "monday", "Malek", "+21698111222", 1, ctx)
    check(wrong_day["status"] == "error", "booking a clinic on the wrong weekday is refused")

    too_many = tools.book_group_session("CL1", "saturday", "Malek", "+21698111222", 7, ctx)
    check(too_many["status"] == "unavailable", "more seats than capacity is refused")

    mine = tools.list_bookings("", "+21698111222", ctx)
    check(len(mine["bookings"]) == 3, "three upcoming bookings for that phone number")

    cancelled = tools.cancel_booking(reference, ctx)
    check(cancelled["status"] == "success" and cancelled["booking"]["charged"] is False, "cancelled free of charge")

    twice = tools.cancel_booking(reference, ctx)
    check(twice["status"] == "error", "a cancelled booking cannot be cancelled again")

    unknown = tools.cancel_booking("PDL-XXXXX", ctx)
    check(unknown["status"] == "error", "an unknown reference is reported, not invented")

    after = tools.list_bookings("Malek", "", ctx)
    check(len(after["bookings"]) == 2, "the cancelled booking is gone from the list")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    return 1 if failed else 0


def test_booking_flow() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
