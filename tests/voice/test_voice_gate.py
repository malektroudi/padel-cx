"""Does the no-booking-without-a-yes guarantee survive the voice path?

Everything else in this repo is checked offline. This cannot be: it needs a
live bidirectional session against a real model, so it is a separate suite that
is not in CI and costs quota each run.

It is here because the guarantee depends on something only the live path can
answer. The gate has to know whether the player has spoken since the read-back.
Get that wrong and a proposal is either never confirmable or confirmable
forever, and the text evals will not notice either way - they did not notice
for weeks, while the agent could not book anything at all by phone.

It also times the call the way a caller experiences it: the silence before the
first audio byte, and how long the agent then talks for. Those two are what
ADK's single turn-duration number runs together, and only one of them is a
caller waiting.

Run:  .venv/Scripts/python.exe tests/voice/test_voice_gate.py
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# a sandbox club, so a test call never writes into the real data
SANDBOX = Path(tempfile.mkdtemp(prefix="padel-voice-"))
shutil.copy(ROOT / "data" / "club.json", SANDBOX / "club.json")
os.environ["PADEL_DATA_DIR"] = str(SANDBOX)

from tests.voice.live_driver import Turn, print_transcript, speak  # noqa: E402
from tests.voice.spoken import (as_digits, digits_said, numbers_said,  # noqa: E402
                                spelled_out)

from padel_cx import store  # noqa: E402

CHECKS: list[tuple[bool, str]] = []

#: Longer than this and a caller thinks the line has dropped.
SILENCE_BUDGET = 8.0
#: Longer than this in one breath and they cannot get a word in.
SPEECH_BUDGET = 25.0


def check(ok: bool, label: str) -> None:
    CHECKS.append((bool(ok), label))
    print(f"{'PASS' if ok else 'FAIL'}  {label}")



def bookings() -> list[dict]:
    return store.active_bookings()


def free_slot() -> str:
    """An hour tomorrow with every court free, so a clinic cannot skew the call."""
    day = store.parse_date("tomorrow")
    slot = next(s for s in store.slot_range(day, 90)
                if not store.is_past(day, s)
                and len(store.free_courts(day, s, 90, "")) == len(store.courts()))
    return store.hhmm(slot)


async def main() -> int:
    hour = free_slot()
    print(f"sandbox: {SANDBOX}\nasking for a court tomorrow at {hour}\n")

    # --- a booking over the phone, turn by turn --------------------------
    transcript = await speak([
        f"Hello, I'd like to book a court tomorrow at {hour} for ninety minutes.",
        "My name is Malek and my number is nine eight, one one one, two two two.",
        "Yes, that's right, please book it.",
    ])
    print_transcript(transcript)
    print()

    if any(t.timed_out for t in transcript):
        check(False, "the live session answered every turn without timing out")
        return 1
    check(True, "the live session answered every turn without timing out")
    check(all(t.audio_bytes > 0 for t in transcript),
          "every turn came back as audio, not just text")

    wrote = [t for t in transcript if "book_court" in t.tools]
    check(len(wrote) >= 2,
          "book_court was called at least twice: once to propose, once to confirm")

    # the proposal must have been spoken before anything was written
    proposal = next((t for t in transcript if "book_court" in t.tools), None)
    check(proposal is not None and proposal.spoken != "",
          "the agent said something back on the turn it proposed the booking")

    # --- the guarantee --------------------------------------------------
    made = bookings()
    check(len(made) == 1, f"exactly one booking exists after the call (found {len(made)})")
    if made:
        booking = made[0]
        check(booking["start_time"] == hour,
              f"the booking is at the hour that was asked for ({hour})")
        check("".join(ch for ch in booking["phone"] if ch.isdigit()) == "98111222",
              f"the phone number survived the call: {booking['phone']!r}")
        check(booking["player_name"].lower().startswith("malek"),
              f"the name survived the call: {booking['player_name']!r}")

    # --- what the caller heard has to be usable --------------------------

    proposal_turn = next(t for t in transcript if "book_court" in t.tools)
    check(digits_said("98111222", proposal_turn.spoken),
          f"the read-back says every digit of the phone number: "
          f"{proposal_turn.spoken[-90:]!r}")

    check(int(made[0]["price"]) in numbers_said(proposal_turn.spoken) if made else False,
          "the player heard the price before agreeing, not only afterwards")

    if made:
        last = transcript[-1]
        check(spelled_out(made[0]["reference"], last.spoken),
              f"the reference {made[0]['reference']} was spelled out correctly: "
              f"{last.spoken[-70:]!r}")
        check(int(made[0]["price"]) in numbers_said(last.spoken),
              f"the price {made[0]['price']:g} was said aloud: "
              f"{sorted(numbers_said(last.spoken))}")

    # --- and the gate was satisfied by the player, not by the agent -------
    # One live session is a single invocation, so this only passes because the
    # gate counts the player's utterances rather than invocations.
    check(len(made) == 1 and len(wrote) >= 2,
          "the gate let the confirmed write through on a later spoken turn, not the first")

    # --- the budget a phone call has -------------------------------------
    # The turn duration the text evals report is almost all speech: 14 seconds
    # of answer is 13 seconds of talking and one of waiting. What a caller
    # feels is the silence before the first audio, so that is what gets a
    # budget. The ceilings are loose on purpose - this is here to catch a turn
    # that sounds like a dropped call or a monologue, not to police a second.
    print()
    for i, turn in enumerate(transcript, 1):
        silence = "never" if turn.to_first_audio is None else f"{turn.to_first_audio:5.2f}s"
        print(f"  turn {i}: {silence} of silence, then {turn.speech_seconds:5.1f}s "
              f"of speech  (whole turn {turn.total or 0:.1f}s)")

    waits = [t.to_first_audio for t in transcript]
    check(all(w is not None for w in waits),
          "the caller heard something back on every turn")
    check(all(w is not None and w <= SILENCE_BUDGET for w in waits),
          f"no turn left the caller in silence for more than {SILENCE_BUDGET:g}s "
          f"(worst {max((w for w in waits if w is not None), default=0):.2f}s)")
    check(all(t.speech_seconds <= SPEECH_BUDGET for t in transcript),
          f"no turn talked for more than {SPEECH_BUDGET:g}s without stopping "
          f"(longest {max(t.speech_seconds for t in transcript):.1f}s)")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    shutil.rmtree(SANDBOX, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
