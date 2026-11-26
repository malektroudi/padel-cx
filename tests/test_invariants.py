"""The invariants that must hold whatever the model does - no API key, no LLM.

Three properties are checked here:
  1. concurrency  - racing writers cannot double-book a court or oversell a clinic
  2. idempotency  - a retried booking returns the first one instead of making a second
  3. the write gate - a booking is not written until the player confirms it in a later turn

Run it:  .venv/Scripts/python.exe tests/test_invariants.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SANDBOX = Path(tempfile.mkdtemp(prefix="padel-inv-"))
shutil.copy(ROOT / "data" / "club.json", SANDBOX / "club.json")
os.environ["PADEL_DATA_DIR"] = str(SANDBOX)
sys.path.insert(0, str(ROOT))

from padel_cx import guardrails, store, tools  # noqa: E402

CHECKS: list[tuple[bool, str]] = []


def check(condition: bool, label: str) -> None:
    CHECKS.append((bool(condition), label))
    print(f"{'PASS' if condition else 'FAIL'}  {label}")


class FakeTool:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeContext:
    def __init__(self, invocation_id: str = "inv-1") -> None:
        self.state: dict[str, object] = {}
        self.invocation_id = invocation_id


def court_fields(day: str, start: str, phone: str) -> dict[str, object]:
    return {
        "kind": "court", "status": "confirmed", "date": day, "start_time": start,
        "duration_minutes": 90, "court_id": "C2", "coach_id": None, "clinic_id": None,
        "player_name": "Racer", "phone": phone, "players": 4, "level": None,
        "price": 60.0, "created_at": "2026-01-01T00:00:00",
    }


def race(fn, n: int) -> list:
    out, lock = [], threading.Lock()

    def run(i: int) -> None:
        try:
            result = fn(i)
        except Exception as exc:  # noqa: BLE001 - the outcome is the data here
            result = type(exc).__name__
        with lock:
            out.append(result)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def main() -> int:
    day = store.parse_date("tomorrow").isoformat()
    store.connect().close()

    # 1. concurrency -------------------------------------------------------
    outcomes = race(lambda i: store.create_booking(court_fields(day, "20:00", f"2160000{i}"), ["C2"])[0], 12)
    conn = store.connect()
    rows = conn.execute("SELECT COUNT(*) n FROM bookings WHERE status='confirmed'").fetchone()["n"]
    slots = conn.execute("SELECT COUNT(*) n FROM reservations").fetchone()["n"]
    conn.close()
    check(outcomes.count("created") == 1, "12 threads racing one court slot: exactly one booking created")
    check(outcomes.count("SlotTaken") == 11, "the other 11 are refused with SlotTaken, not silently dropped")
    check(rows == 1 and slots == 3, "the database holds 1 booking and its 3 half-hour slots, no orphans")

    seats = race(
        lambda i: store.create_booking(
            {**court_fields(store.parse_date("saturday").isoformat(), "10:00", f"21611{i:03d}"),
             "kind": "group_training", "court_id": "C4", "coach_id": "CO1", "clinic_id": "CL1",
             "duration_minutes": 90, "players": 1, "price": 35.0},
            [],
        )[0],
        12,
    )
    check(seats.count("created") == 8 and seats.count("full") == 4,
          "12 threads for 8 clinic seats: 8 booked, 4 told it is full")

    # 2. idempotency -------------------------------------------------------
    first = store.create_booking(court_fields(day, "08:00", "21698111222"), ["C3"])
    again = store.create_booking(court_fields(day, "08:00", "21698111222"), ["C3"])
    check(first[0] == "created" and again[0] == "duplicate", "the same request twice is written once")
    check(first[1]["reference"] == again[1]["reference"], "the retry gets the original reference back")

    store.cancel_booking_row(first[1]["reference"])
    rebooked = store.create_booking(court_fields(day, "08:00", "21698111222"), ["C3"])
    check(rebooked[0] == "created", "after cancelling, the same slot can be booked again")
    check(rebooked[1]["reference"] != first[1]["reference"], "the rebooking is a new booking, not the cancelled one")

    # 3. the write gate ----------------------------------------------------
    args = {"date_text": "tomorrow", "time_text": "18:00", "duration_minutes": 90,
            "court_id": "C1", "player_name": "Malek", "phone": "98111222", "players": 4}

    ctx = FakeContext("inv-1")
    blocked = guardrails.require_confirmation(FakeTool("book_court"), args, ctx)
    check(blocked is not None and blocked["status"] == "confirmation_required",
          "a first booking call is intercepted, not executed")
    check("Court 1" in blocked["read_back"] and "60" in blocked["read_back"],
          "the read-back names the court and the price the player must agree to")

    same_turn = guardrails.require_confirmation(FakeTool("book_court"), args, ctx)
    check(same_turn is not None, "proposing and confirming inside one turn is still blocked")

    later = FakeContext("inv-2")
    later.state.update(ctx.state)
    check(guardrails.require_confirmation(FakeTool("book_court"), args, later) is None,
          "the same call in a later turn is allowed through")
    check(later.state.get("pending_write") is None, "the pending write is cleared once it is allowed")

    reworded = FakeContext("inv-3")
    reworded.state["pending_write"] = {
        "fingerprint": guardrails.fingerprint("book_court", args), "invocation_id": "inv-2"}
    restated = dict(args, date_text=store.parse_date("tomorrow").isoformat(), time_text="6pm")
    check(guardrails.require_confirmation(FakeTool("book_court"), restated, reworded) is None,
          "rewording the same slot ('tomorrow 6pm' -> an ISO date) does not force a second ask")

    switched = FakeContext("inv-4")
    switched.state["pending_write"] = {
        "fingerprint": guardrails.fingerprint("book_court", args), "invocation_id": "inv-2"}
    check(guardrails.require_confirmation(FakeTool("book_court"), dict(args, court_id="C4"), switched) is not None,
          "swapping the court after the read-back needs a fresh confirmation")

    free = FakeContext("inv-5")
    check(guardrails.require_confirmation(FakeTool("check_court_availability"), {}, free) is None,
          "read-only tools are never gated")
    check(guardrails.require_confirmation(FakeTool("cancel_booking"), {"reference": "PDL-ZZZZZ"}, free) is not None,
          "cancelling is gated too")

    # the gate is a callback, so the tool itself still writes when called directly
    before = len(store.active_bookings())
    tools.book_court("tomorrow", "18:00", 90, "C1", "Malek", "98111222", 4, FakeContext())
    check(len(store.active_bookings()) == before + 1, "the tool under the gate still works when it is let through")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    return 1 if failed else 0


def test_invariants() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
