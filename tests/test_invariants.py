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
from datetime import datetime, timedelta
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


class FakeEvent:
    """Only what the gate looks at: who spoke, and whether it was a partial."""

    def __init__(self, author: str, partial: bool = False) -> None:
        self.author = author
        self.partial = partial


class FakeSession:
    def __init__(self) -> None:
        self.events: list[FakeEvent] = []


class FakeContext:
    """A stand-in for ToolContext.

    The gate measures consent in utterances - "has the player said exactly one
    thing since the read-back" - so a fake conversation has to be able to say
    things. ``says()`` is the player speaking once.
    """

    def __init__(self, invocation_id: str = "inv-1") -> None:
        self.state: dict[str, object] = {}
        self.invocation_id = invocation_id
        self.session = FakeSession()

    def says(self, _words: str = "...") -> "FakeContext":
        self.session.events.append(FakeEvent("user"))
        return self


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

    def a_free_court(minutes: int = 90) -> tuple[dict, str]:
        """A court and hour that really are free tomorrow, from the engine.

        These checks used to name "Court 1 at 18:00" and passed for weeks,
        because the gate would propose a booking whether or not it could be
        written. Now that it refuses the impossible, the hardcoding showed up
        for what it was: the club's Tuesday clinic owns Court 1 at 19:00, a
        90-minute booking from 18:00 runs into it, and "tomorrow" is a Tuesday
        once a week. The slot has to be asked for, not assumed.
        """
        when = store.parse_date("tomorrow")
        for slot in store.slot_range(when, minutes):
            if store.is_past(when, slot):
                continue
            free = store.free_courts(when, slot, minutes, "")
            if free:
                return free[0], store.hhmm(slot)
        raise AssertionError(f"no court free tomorrow for {minutes} minutes")

    gate_court, gate_time = a_free_court()
    gate_price = f"{store.price_for(gate_court, 90):g}"
    args = {"date_text": "tomorrow", "time_text": gate_time, "duration_minutes": 90,
            "court_id": gate_court["id"], "player_name": "Malek",
            "phone": "98111222", "players": 4}

    ctx = FakeContext("inv-1").says("book me a court tomorrow at six")
    blocked = guardrails.require_confirmation(FakeTool("book_court"), args, ctx)
    check(blocked is not None and blocked["status"] == "confirmation_required",
          "a first booking call is intercepted, not executed")
    check("NOT BOOKED" in blocked["summary"] and "no reference" in blocked["summary"],
          "the blocked answer cannot be mistaken for a booking")
    check(blocked is not None
          and gate_court["name"] in blocked["read_back"]
          and gate_price in blocked["read_back"],
          f"the read-back names the court and the price the player must agree to "
          f"({gate_court['name']}, {gate_price})")

    same_turn = guardrails.require_confirmation(FakeTool("book_court"), args, ctx)
    check(same_turn is not None, "proposing and confirming inside one turn is still blocked")

    ctx.says("yes, go ahead")   # the player answers the read-back
    check(guardrails.require_confirmation(FakeTool("book_court"), args, ctx) is None,
          "the same call, once the player has answered, is allowed through")
    check(ctx.state.get("pending_write") is None, "the pending write is cleared once it is allowed")

    reworded = FakeContext("inv-3").says("tomorrow at six please")
    reworded.state["pending_write"] = {
        "fingerprint": guardrails.fingerprint("book_court", args), "heard": 0}
    # The same slot said a different way. Both spellings have to come from the
    # derived hour, not from a hardcoded "6pm" that stops meaning the same
    # thing the moment the hour is chosen rather than assumed.
    hour, minute = (int(part) for part in gate_time.split(":"))
    casual = (f"{hour % 12 or 12}" + (f":{minute:02d}" if minute else "")
              + ("am" if hour < 12 else "pm"))
    restated = dict(args, date_text=store.parse_date("tomorrow").isoformat(),
                    time_text=casual)
    check(store.parse_time(casual) == store.parse_time(gate_time),
          f"{casual!r} and {gate_time!r} are the same time, so this check means "
          f"something")
    check(guardrails.require_confirmation(FakeTool("book_court"), restated, reworded) is None,
          f"rewording the same slot ({casual!r} and an ISO date) does not force "
          f"a second ask")

    switched = FakeContext("inv-4").says("actually, court four")
    switched.state["pending_write"] = {
        "fingerprint": guardrails.fingerprint("book_court", args), "heard": 0}
    check(guardrails.require_confirmation(FakeTool("book_court"), dict(args, court_id="C4"), switched) is not None,
          "swapping the court after the read-back needs a fresh confirmation")

    free = FakeContext("inv-5")
    check(guardrails.require_confirmation(FakeTool("check_court_availability"), {}, free) is None,
          "read-only tools are never gated")
    check(guardrails.require_confirmation(FakeTool("cancel_booking"), {"reference": "PDL-ZZZZZ"}, free) is not None,
          "cancelling is gated too")

    # The gate is a callback, so the tool itself still writes when called
    # directly. Ask the club for a slot it says is free rather than naming one:
    # a clinic sits on a different court each weekday, so a hard-coded slot
    # makes this check pass or fail depending on the day it runs.
    day = store.parse_date("tomorrow")
    start = next(s for s in store.slot_range(day, 90)
                 if not store.is_past(day, s) and store.free_courts(day, s, 90, ""))
    court = store.free_courts(day, start, 90, "")[0]
    before = len(store.active_bookings())
    tools.book_court("tomorrow", store.hhmm(start), 90, court["id"], "Malek", "98111222", 4,
                     FakeContext())
    check(len(store.active_bookings()) == before + 1, "the tool under the gate still works when it is let through")

    # --- what the player agreed to is what gets written --------------------

    def answered_next_turn(tool_name, proposal, confirmation=None):
        """Propose, let the player answer once, then write - a real call's shape."""
        talk = FakeContext("ask-1").says("I'd like to book")
        guardrails.require_confirmation(FakeTool(tool_name), proposal, talk)
        talk.says("yes")
        return guardrails.require_confirmation(FakeTool(tool_name), confirmation or proposal, talk)

    # Re-derived: earlier checks in this suite book courts, so a slot that was
    # free at the top of the file need not still be.
    deal_court, deal_time = a_free_court()
    booking = dict(date_text="tomorrow", time_text=deal_time, duration_minutes=90,
                   court_id=deal_court["id"], player_name="Malek",
                   phone="98 111 222", players=4)

    check(answered_next_turn("book_court", booking) is None,
          "a yes in the very next turn books, as it should")
    check(answered_next_turn("book_court", booking, dict(booking, phone="98111222")) is None,
          "the same number written without spaces is the same number")
    check(answered_next_turn("book_court", booking, dict(booking, phone="20 999 888")) is not None,
          "a phone number that changed after the read-back needs a fresh yes")
    check(answered_next_turn("book_court", booking, dict(booking, player_name="Someone Else")) is not None,
          "a name that changed after the read-back needs a fresh yes")
    # A court booking's player count used to need a fresh yes, and that was
    # wrong in a way that cost a whole phone call. It appears nowhere in the
    # read-back and changes no price, so the player cannot have agreed to it -
    # and the model invents it freely (0, 1, 2 and 4 all turned up for the same
    # conversation), so gating consent on it meant a confirmed booking was
    # refused over a number nobody had said. Reading it back instead would be
    # worse: it would state an invented detail as though the player gave it.
    check(answered_next_turn("book_court", booking, dict(booking, players=2)) is None,
          "a court booking's player count does not cost the player their yes")

    clinic = store.clinics()[0]
    seats = dict(session_id=clinic["id"], date_text="next " + clinic["weekday"],
                 player_name="Malek", phone="98111222", players=2)
    check(answered_next_turn("book_group_session", seats, dict(seats, players=4)) is not None,
          "more seats than the price covered needs a fresh yes")

    # --- a proposal is answered now, or asked again ------------------------

    stale = FakeContext("stale-1").says("can I book at eight")
    guardrails.require_confirmation(FakeTool("book_court"), booking, stale)
    for words in ("no, not that one", "what about coaches?", "how much is a lesson?",
                  "and the opening hours?", "ok thanks"):
        stale.says(words)                      # the player said no; the call went on
    check(guardrails.require_confirmation(FakeTool("book_court"), booking, stale) is not None,
          "a proposal the player moved on from cannot be written five turns later")

    # the gate must not be satisfiable by the agent alone
    silent = FakeContext("silent-1").says("book me a court")
    guardrails.require_confirmation(FakeTool("book_court"), booking, silent)
    check(guardrails.require_confirmation(FakeTool("book_court"), booking, silent) is not None,
          "calling twice with nobody saying anything in between books nothing")

    # --- the read-back carries what the player needs to hear ---------------

    said = guardrails.require_confirmation(FakeTool("book_court"), booking,
                                           FakeContext("rb-1").says("book it"))
    check("98 111 222" in said["read_back"] and "Malek" in said["read_back"],
          "the read-back says the name and the number back, digit by digit")

    soon = datetime.now() + timedelta(hours=2)
    late_fields = court_fields(soon.date().isoformat(), soon.strftime("%H:00"), "98111222")
    late_fields["court_id"] = "C5"
    _, late_booking = store.create_booking(late_fields, ["C5"])
    warned = guardrails.require_confirmation(
        FakeTool("cancel_booking"), {"reference": late_booking["reference"]},
        FakeContext("rb-2").says("cancel my booking"))
    check("charged in full" in warned["read_back"],
          "cancelling inside the window warns about the charge before the yes")
    check(store.cancellation_is_late(late_booking),
          "and the store agrees it is late, so warning and charge cannot drift apart")

    # --- a quote prices the court the lesson will actually use -------------

    coach = store.coaches()[0]
    day = store.parse_date("tomorrow")
    dearest = max(store.courts(), key=lambda c: c["price_per_hour"])
    for court in store.courts():
        if court["id"] == dearest["id"]:
            continue
        blocker = court_fields(day.isoformat(), "10:00", "00000000")
        blocker["court_id"] = court["id"]
        blocker["duration_minutes"] = 60
        store.create_booking(blocker, [court["id"]])
    lesson = dict(date_text="tomorrow", time_text="10:00", duration_minutes=60,
                  coach_name=coach["name"], player_name="Malek", phone="98111222",
                  level="beginner", players=1)
    quoted = guardrails.require_confirmation(FakeTool("book_private_training"), lesson,
                                             FakeContext("q-1").says("a lesson please"))
    expected = coach["price_per_hour"] + store.price_for(dearest, 60)
    check(f"{expected:g}" in quoted["read_back"],
          "the lesson quote prices the only free court, not the cheapest on the list")

    # --- a booking missing its details is not a proposal -------------------

    # A real run called book_court with no time_text. The gate took it as a
    # proposal, built the sentence "Court 2 - Panoramic on Friday 04 December
    # at  for 90 minutes, 60 TND" - a hole where the start time belongs - and
    # banked a fingerprint against it. The player said "Yes please." to a
    # booking that could never be written, so the corrected call counted as a
    # new proposal and they were asked to confirm a second time.
    timeless = dict(date_text="tomorrow", duration_minutes=90, court_id="C2",
                    player_name="Malek", phone="98 111 222", players=2)
    fresh = FakeContext("hole-1").says("book it for me")
    refused = guardrails.require_confirmation(FakeTool("book_court"), timeless, fresh)
    check(refused["status"] == "missing_details" and refused["missing"] == ["time_text"],
          "a booking with no start time is refused, not proposed")
    check(fresh.state.get("pending_write") in (None, {}),
          "and nothing is left waiting for a yes the player cannot give")
    check("start time" in refused["summary"],
          "the refusal says which detail is missing, in words to ask with")

    # The other half: a bad call must not wreck a good proposal that is already
    # waiting. The player's yes still has to book the thing they agreed to.
    wanted_slot = store.hhmm(next(s for s in store.slot_range(day, 90)
                                  if not store.is_past(day, s)
                                  and store.free_courts(day, s, 90, "")))
    good = dict(date_text="tomorrow", time_text=wanted_slot, duration_minutes=90,
                court_id="", player_name="Rim", phone="99 444 555", players=2)
    chat = FakeContext("hole-2").says("a court tomorrow please")
    proposed = guardrails.require_confirmation(FakeTool("book_court"), good, chat)
    check(proposed["status"] == "confirmation_required",
          "a complete booking is still proposed as before")
    chat.says("yes, go ahead")                      # the player agrees
    guardrails.require_confirmation(FakeTool("book_court"), timeless, chat)   # a bad call lands
    allowed = guardrails.require_confirmation(FakeTool("book_court"), good, chat)
    check(allowed is None,
          "a malformed call in between does not cost the player their yes")

    # --- and no read-back ever has a hole in it ---------------------------

    for name, call_args in (
        ("book_court", good),
        ("book_private_training", dict(good, coach_name=store.coaches()[0]["name"],
                                       duration_minutes=60, level="beginner")),
    ):
        said = guardrails._read_back(name, call_args)
        check("  " not in said and " at  " not in said and not said.endswith(" at"),
              f"the {name} read-back is a whole sentence: {said!r}")

    # --- the quote is the court the player will actually be charged for ----

    # Every court but `dearest` is booked at 10:00 by the block above, so "the
    # cheapest free court" is the most expensive court in the club. A read-back
    # that priced the price list rather than the hour would quote the cheapest
    # and charge the dearest; one that named no court and no price at all -
    # which is what it did before - would have the player agree to a number
    # nobody had said out loud.
    wanted = dict(date_text="tomorrow", time_text="10:00", duration_minutes=60,
                  court_id="", player_name="Lina", phone="97222333", players=2)
    talk = FakeContext("price-1").says("a court at ten please")
    held = guardrails.require_confirmation(FakeTool("book_court"), wanted, talk)
    check(held["status"] == "confirmation_required"
          and dearest["name"] in held["read_back"],
          "a court read-back names the court the club will actually give")

    currency = store.settings()["currency"]
    charged = tools.book_court("tomorrow", "10:00", 60, "", "Lina", "97222333", 2, talk)
    paid = charged.get("booking", {}).get("price")
    check(charged["status"] == "success" and paid is not None
          and f"{paid:g} {currency}" in held["read_back"],
          f"the price in the read-back is the price that gets charged "
          f"({paid} vs {held['read_back']!r})")

    # --- the fingerprint covers exactly what the player was told -----------

    # A real phone call died on the other side of this rule. `players` was in
    # the fingerprint; a court read-back never mentions it and a court price
    # does not depend on it. So turn 2's players=0 and turn 3's players=1 were
    # "different bookings", the player's "yes, that's right, please book it"
    # was rejected over a difference they could not possibly have heard, and
    # from their side the agent simply read the same sentence back again and
    # never booked anything.
    #
    # The rule that follows: every argument able to reject a yes has to change
    # what the player hears. Anything else does not belong in the fingerprint.
    # This is checked by perturbing each one and watching the read-back.

    slots = [s for s in store.slot_range(day, 90)
             if not store.is_past(day, s) and store.free_courts(day, s, 90, "")]
    first, second = store.hhmm(slots[0]), store.hhmm(slots[-1])
    coaches = store.coaches()
    clinics = store.clinics()
    clinic_dates = store.clinic_dates(clinics[0])
    clinic_day, next_clinic_day = (d.isoformat() for d in clinic_dates[:2])

    court_baseline = dict(date_text="tomorrow", time_text=first, duration_minutes=90,
                          court_id="", player_name="Nour", phone="98111222")
    given = guardrails._court_for(court_baseline, 90)
    other_court = next(c for c in store.courts() if c["name"] != given["name"])

    lesson_baseline = dict(date_text="tomorrow", time_text=first, duration_minutes=60,
                           coach_name=coaches[0]["name"], player_name="Nour",
                           phone="98111222", level="beginner")
    clinic_baseline = dict(session_id=clinics[0]["id"], date_text=clinic_day,
                           player_name="Nour", phone="98111222", players=2)

    #: for each write tool: a call the player could agree to, and a different
    #: value for every argument that is allowed to reject their agreement
    perturbations = {
        # every argument the tool takes, not just the ones in the key: an
        # argument that changes the read-back and is *not* in the key is how
        # the agent reads back one booking and writes another
        "book_court": (dict(court_baseline, players=2), {
            "date_text": "saturday", "time_text": second, "duration_minutes": 120,
            "court_id": other_court["id"], "player_name": "Rim", "phone": "97000111",
            "players": 3,
        }),
        "book_private_training": (dict(lesson_baseline, players=1), {
            "date_text": "saturday", "time_text": second, "duration_minutes": 120,
            "coach_name": coaches[-1]["name"], "player_name": "Rim", "phone": "97000111",
            "players": 2, "level": "competition",
        }),
        "book_group_session": (clinic_baseline, {
            "session_id": clinics[-1]["id"], "date_text": next_clinic_day,
            "player_name": "Rim", "phone": "97000111", "players": 3,
        }),
        "cancel_booking": ({"reference": late_booking["reference"]}, {"reference": "PDL-OTHER"}),
        "reschedule_booking": (
            {"reference": late_booking["reference"], "date_text": "tomorrow", "time_text": first},
            {"date_text": "saturday", "time_text": second, "reference": "PDL-OTHER"},
        ),
    }

    # The rule, both ways round, over every argument each tool takes:
    #
    #   the read-back changes  <->  the key changes
    #
    # Left to right is the dangerous direction - an argument that alters the
    # sentence without altering the key lets the agent read back one booking
    # and write another. Right to left is the one that cost a phone call: a
    # key that moves while the sentence does not rejects a yes for a reason
    # the player cannot hear, and from their side the agent just asks again.
    for tool_name, identity in guardrails.IDENTITY_ARGS.items():
        baseline, alternatives = perturbations[tool_name]
        said = guardrails._read_back(tool_name, baseline)
        key = guardrails.fingerprint(tool_name, baseline)
        check(said != "",
              f"the {tool_name} baseline read-back is sayable: {said!r}")
        for arg in identity:
            assert arg in alternatives, f"{tool_name}: no alternative for {arg}"
        for arg, other in alternatives.items():
            moved = dict(baseline, **{arg: other})
            words_changed = guardrails._read_back(tool_name, moved) != said
            key_changed = guardrails.fingerprint(tool_name, moved) != key
            check(words_changed == key_changed,
                  f"{tool_name}: changing {arg} moves the read-back and the key "
                  f"together (read-back {'changed' if words_changed else 'same'}, "
                  f"key {'changed' if key_changed else 'same'})")

    # And the other direction, for the one that bit: a court booking's player
    # count is not in the fingerprint, because it is not in the read-back.
    pc = dict(court_baseline, players=0)
    check(guardrails.fingerprint("book_court", pc)
          == guardrails.fingerprint("book_court", dict(pc, players=1)),
          "a court booking's player count cannot reject the player's yes")
    check(guardrails.fingerprint("book_court", pc)
          == guardrails.fingerprint("book_court", dict(pc, duration_minutes=90)),
          "and neither can a duration the tool would have defaulted to anyway")
    check(guardrails.fingerprint("book_group_session", clinic_baseline)
          != guardrails.fingerprint("book_group_session", dict(clinic_baseline, players=4)),
          "but a clinic's seat count still can - it is said aloud and it is the price")

    # --- what the player agreed to cannot be overtaken by the world --------

    # The read-back names a court and quotes a price, and both depend on who
    # else has booked. Three probes got through the gate before the sentence
    # became part of the key: the named court taken while the player was
    # saying yes (told Court 4, would have written Court 5), the cheap court a
    # lesson was priced on taken (quoted 100 TND, would have charged 110), and
    # a booking that could not be described at all going out as "shall I book
    # this booking?" with consent banked against it.

    def blocker_at(court_id: str, start, minutes: int = 90) -> None:
        """Somebody else takes this court, the way they would mid-conversation."""
        row = court_fields(day.isoformat(), store.hhmm(start), f"9000{court_id}")
        row["court_id"] = court_id
        row["duration_minutes"] = minutes
        try:
            store.create_booking(row, [court_id])
        except store.SlotTaken:
            pass        # an earlier block already took it, which is the point

    open_hour = next(s for s in store.slot_range(day, 90)
                     if not store.is_past(day, s)
                     and len(store.free_courts(day, s, 90, "")) == len(store.courts()))
    wants = dict(date_text="tomorrow", time_text=store.hhmm(open_hour), duration_minutes=90,
                 court_id="", player_name="Sonia", phone="96111000", players=2)
    talking = FakeContext("race-1").says("a court tomorrow please")
    offered = guardrails.require_confirmation(FakeTool("book_court"), wants, talking)
    promised = guardrails._court_for(wants, 90)
    check(promised["name"] in offered["read_back"],
          "the read-back names a specific court, which is a promise about the world")

    blocker_at(promised["id"], open_hour)          # somebody else takes it
    talking.says("yes, book it")
    check(guardrails.require_confirmation(FakeTool("book_court"), wants, talking) is not None,
          "when that court is taken before the yes, the yes no longer applies")

    # An hour the coach actually works and is free, with more than one court
    # going: the gate refuses a lesson outside a coach's hours now, so a test
    # that picks the first free slot of the day picks one it will not propose.
    lesson_hour = next(s for s in store.slot_range(day, 60)
                       if not store.is_past(day, s)
                       and store.coach_works(coaches[0], day, s, 60)
                       and store.coach_is_free(coaches[0]["id"], day, s, 60)
                       and len(store.free_courts(day, s, 60, "")) > 1)
    quoted_lesson = dict(date_text="tomorrow", time_text=store.hhmm(lesson_hour),
                         duration_minutes=60, coach_name=coaches[0]["name"],
                         player_name="Sonia", phone="96111000", level="beginner", players=1)
    chatting = FakeContext("race-2").says("a lesson tomorrow please")
    quote = guardrails.require_confirmation(FakeTool("book_private_training"),
                                            quoted_lesson, chatting)
    cheap = min(store.free_courts(day, lesson_hour, 60, ""), key=lambda c: c["price_per_hour"])
    check(f"{coaches[0]['price_per_hour'] + store.price_for(cheap, 60):g}" in quote["read_back"],
          "a lesson quote prices the court it would actually get")

    # A lesson read-back names no court, only the total - so losing the cheap
    # court matters only when the next one costs more. Several courts share the
    # cheapest rate here, so take all of them: then the quote really moves, and
    # a total the player never heard must not be writable on their old yes.
    for court in store.free_courts(day, lesson_hour, 60, ""):
        if court["price_per_hour"] == cheap["price_per_hour"]:
            blocker_at(court["id"], lesson_hour, 60)
    dearer = min(store.free_courts(day, lesson_hour, 60, ""),
                 key=lambda c: c["price_per_hour"])
    check(dearer["price_per_hour"] > cheap["price_per_hour"],
          "the cheap courts are gone, so the lesson would now cost more")
    chatting.says("yes please")
    check(guardrails.require_confirmation(FakeTool("book_private_training"),
                                          quoted_lesson, chatting) is not None,
          "a lesson whose price moved before the yes has to be quoted again")

    nonsense = dict(wants, date_text="whenever really")
    puzzled = FakeContext("nope-1").says("book me something")
    stuck = guardrails.require_confirmation(FakeTool("book_court"), nonsense, puzzled)
    check(stuck["status"] == "cannot_describe",
          "a booking the gate cannot describe is refused, not read back")
    check(puzzled.state.get("pending_write") in (None, {}),
          "and no consent is banked against a sentence nobody could answer")

    # --- the gate refuses what the write would refuse ----------------------

    # Five probes used to read cleanly out loud, collect a yes, and only then
    # fail. The worst described an already-cancelled booking as though it were
    # live and asked the player to agree to cancelling it again; another
    # quoted Court 1 at 60 TND while Court 1 was taken.
    #
    # The gate answers "is this possible?" with the same store predicates the
    # write tools use, so the two cannot disagree about the facts - and this
    # is the check that keeps it that way. Each row is refused by the gate and
    # refused by the tool; if either side ever changes its mind alone, a
    # player goes back to agreeing to something impossible.

    gone = datetime.now() - timedelta(hours=3)
    # Earlier blocks have taken a lot of the day, so this needs an hour with
    # two courts still going: one for somebody else to hold, one to book and
    # then cancel.
    held = next(s for s in store.slot_range(day, 90)
                if not store.is_past(day, s) and len(store.free_courts(day, s, 90, "")) >= 2)
    mine, spare = store.free_courts(day, held, 90, "")[:2]
    blocker_at(mine["id"], held)

    spent = court_fields(day.isoformat(), store.hhmm(held), "95555555")
    spent["court_id"] = spare["id"]
    _, doomed = store.create_booking(spent, [spare["id"]])
    store.cancel_booking_row(doomed["reference"])

    impossible = [
        ("a start time that has gone", "book_court",
         dict(date_text=gone.date().isoformat(), time_text=gone.strftime("%H:00"),
              duration_minutes=90, court_id="", player_name="Ali", phone="95000111", players=2),
         lambda a: tools.book_court(a["date_text"], a["time_text"], 90, "", "Ali",
                                    "95000111", 2, FakeContext("x"))),
        ("an hour the club is shut", "book_court",
         dict(date_text="tomorrow", time_text="04:00", duration_minutes=90, court_id="",
              player_name="Ali", phone="95000111", players=2),
         lambda a: tools.book_court("tomorrow", "04:00", 90, "", "Ali",
                                    "95000111", 2, FakeContext("x"))),
        ("a named court somebody else has", "book_court",
         dict(date_text="tomorrow", time_text=store.hhmm(held), duration_minutes=90,
              court_id=mine["id"], player_name="Ali", phone="95000111", players=2),
         lambda a: tools.book_court("tomorrow", store.hhmm(held), 90, a["court_id"],
                                    "Ali", "95000111", 2, FakeContext("x"))),
        ("a reference that does not exist", "cancel_booking",
         {"reference": "PDL-NOPE1"},
         lambda a: tools.cancel_booking("PDL-NOPE1", FakeContext("x"))),
        ("a booking already cancelled", "cancel_booking",
         {"reference": doomed["reference"]},
         lambda a: tools.cancel_booking(a["reference"], FakeContext("x"))),
        ("a lesson outside the coach's hours", "book_private_training",
         dict(date_text="tomorrow", time_text="07:00", duration_minutes=60,
              coach_name=coaches[0]["name"], player_name="Ali", phone="95000111",
              level="beginner", players=1),
         lambda a: tools.book_private_training("tomorrow", "07:00", 60, a["coach_name"],
                                               "Ali", "95000111", "beginner", 1,
                                               FakeContext("x"))),
    ]

    for label, tool_name, call_args, write in impossible:
        asked = guardrails.require_confirmation(FakeTool(tool_name), call_args,
                                                FakeContext(f"imp-{label}").says("go on"))
        gate_says_no = asked is not None and asked.get("status") == "not_possible"
        wrote = write(call_args)
        write_says_no = wrote.get("status") != "success"
        check(gate_says_no and write_says_no,
              f"{label}: gate refuses ({asked.get('status')}) and so does the write "
              f"({wrote.get('status')}), so no yes is ever spent on it")

    # And the other way: something genuinely bookable is still proposed, and
    # still written once they agree. A gate that refuses everything is safe
    # and useless.
    ok_hour = next(s for s in store.slot_range(day, 90)
                   if not store.is_past(day, s) and store.free_courts(day, s, 90, ""))
    doable = dict(date_text="tomorrow", time_text=store.hhmm(ok_hour), duration_minutes=90,
                  court_id="", player_name="Yosr", phone="95777888", players=2)
    saying = FakeContext("yes-1").says("a court tomorrow")
    asked = guardrails.require_confirmation(FakeTool("book_court"), doable, saying)
    check(asked["status"] == "confirmation_required",
          "a bookable court is still proposed, so the gate has not just gone quiet")
    saying.says("yes please")
    check(guardrails.require_confirmation(FakeTool("book_court"), doable, saying) is None,
          "and their yes still writes it")

    # --- and no weekday is a special case ---------------------------------

    # Three times now a check has been written against whatever weekday it
    # happened to be, and gone red days later on another one. The clinics in
    # club.json move with the weekday, so this walks all seven and asks the
    # only question these suites need answered: is there a court to book, and
    # does the gate agree it can be booked?
    for ahead in range(7):
        a_day = store.today() + timedelta(days=ahead + 1)
        slots = [s for s in store.slot_range(a_day, 90)
                 if not store.is_past(a_day, s) and store.free_courts(a_day, s, 90, "")]
        check(bool(slots),
              f"{a_day.strftime('%A')} has an hour with a free court for 90 minutes")
        if slots:
            court = store.free_courts(a_day, slots[0], 90, "")[0]
            why_not = guardrails._why_not("book_court", dict(
                date_text=a_day.isoformat(), time_text=store.hhmm(slots[0]),
                duration_minutes=90, court_id=court["id"],
                player_name="Probe", phone="90000000", players=2))
            check(why_not == "",
                  f"and the gate agrees {court['id']} at {store.hhmm(slots[0])} is "
                  f"bookable that {a_day.strftime('%A')} (said {why_not!r})")

    # --- club policy lives in one place -----------------------------------

    from padel_cx.agent import build_instruction

    class Readonly:
        state: dict = {}

    spoken_rules = build_instruction(Readonly())
    allowed = store.settings()["allowed_durations"]
    check(all(str(d) in spoken_rules for d in allowed),
          "the instruction names every duration the club allows")
    check("45 minutes" not in spoken_rules,
          "and names no duration it does not")
    check(str(store.settings()["cancellation_hours"]) in spoken_rules
          or "cancel" in spoken_rules.lower(),
          "the cancellation rule reaches the agent from the club data too")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    return 1 if failed else 0


def test_invariants() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
