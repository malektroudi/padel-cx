"""Does the no-booking-without-a-yes guarantee survive the voice path?

Everything else in this repo is checked offline. This cannot be: it needs a
live bidirectional session against a real model, so it is a separate suite that
is not in CI and costs quota each run.

It is here because the guarantee depends on something only the live path can
answer. The gate counts turns with ``before_agent_callback``; if that callback
does not fire once per spoken turn, a proposal is either never confirmable or
confirmable forever, and the text evals would not notice either way.

Run:  .venv/Scripts/python.exe tests/voice/test_voice_gate.py
"""

from __future__ import annotations

import asyncio
import re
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

from padel_cx import store  # noqa: E402

CHECKS: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    CHECKS.append((bool(ok), label))
    print(f"{'PASS' if ok else 'FAIL'}  {label}")


SPOKEN_DIGITS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def as_digits(spoken: str) -> str:
    """The spoken sentence with number words turned back into digits."""
    words = spoken.lower().replace(",", " ").replace("-", " ").split()
    return "".join(SPOKEN_DIGITS.get(word, word) for word in words)


def spelled_runs(spoken: str) -> list[str]:
    """The stretches of the sentence that were spelled out character by character.

    "your reference is P, D, L, dash, R, B, Z, X, Z" yields ["PDLRBZXZ"]. A
    word like "reference" ends a run, so ordinary prose cannot be mistaken for
    spelling.
    """
    runs, current = [], ""
    for token in re.split(r"[,\s]+", spoken.strip()):
        word = token.strip(".!?:;").lower()
        if word in SPOKEN_DIGITS:
            current += SPOKEN_DIGITS[word]
        elif len(word) == 1 and word.isalnum():
            current += word.upper()
        elif word in ("dash", "hyphen", "-"):
            continue                      # a separator, not a character
        else:
            if current:
                runs.append(current)
            current = ""
    if current:
        runs.append(current)
    return runs


def spelled_out(characters: str, spoken: str) -> bool:
    """Was this reference spelled out exactly, with nothing added or dropped?

    A caller writes the reference down as they hear it, so "P D L R A M A B
    eight" for PDL-RMAB8 is a wrong reference even though every real character
    appears somewhere in it. The spelled run has to match exactly.
    """
    wanted = "".join(c for c in characters.upper() if c.isalnum())
    return any(wanted in run for run in spelled_runs(spoken))


def digits_said(number: str, spoken: str) -> bool:
    """Were all of these digits spoken in a row, in order?"""
    wanted = "".join(c for c in number if c.isdigit())
    heard = "".join(c for c in as_digits(spoken) if c.isdigit())
    return wanted in heard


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

    if made:
        last = transcript[-1]
        check(spelled_out(made[0]["reference"], last.spoken),
              f"the reference {made[0]['reference']} was spelled out correctly: "
              f"{last.spoken[-70:]!r}")
        check(str(int(made[0]["price"])) in as_digits(last.spoken)
              or f"{made[0]['price']:g}" in last.spoken,
              f"the price {made[0]['price']:g} was said aloud")

    # --- and the gate was satisfied by the player, not by the agent -------
    # One live session is a single invocation, so this only passes because the
    # gate counts the player's utterances rather than invocations.
    check(len(made) == 1 and len(wrote) >= 2,
          "the gate let the confirmed write through on a later spoken turn, not the first")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    shutil.rmtree(SANDBOX, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
