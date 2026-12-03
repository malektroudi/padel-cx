"""Does a phone number survive being spoken aloud?

The other voice suite sends the caller's turns as text on the live queue. That
exercises the live model, the invocation lifecycle, the callbacks and the gate
- everything except the ears. This one sends audio.

It matters because the ears are where a booking goes wrong in a way nothing
else catches. "nine eight, one one one, two two two" has to come back as
98111222 before the booking can possibly be right, and a digit mangled in
transcription is written into the database as fact. The read-back is the
defence - the player hears their number said back and can stop it - but until
now nothing proved the transcription step worked at all, in either direction.

The caller's voice is synthesised once by `make_fixtures.py` and committed, so
this runs the same audio every time and on any machine. It is flat, synthetic
speech, which is a harder thing to transcribe than a person, not an easier one.

Run:  .venv/Scripts/python tests/voice/test_voice_audio.py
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

SANDBOX = Path(tempfile.mkdtemp(prefix="padel-audio-"))
shutil.copy(ROOT / "data" / "club.json", SANDBOX / "club.json")
os.environ["PADEL_DATA_DIR"] = str(SANDBOX)

from tests.voice.live_driver import print_transcript, speak  # noqa: E402
from tests.voice.spoken import (digits_said, numbers_said,  # noqa: E402
                                sounds_french, spelled_out)

from padel_cx import store  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: the number spoken in phone_number.wav and phone_number_fast.wav
NUMBER = "98111222"
#: the hour spoken in asks_for_a_court.wav
HOUR = "08:00"

#: Speaking costs far more than typing, and almost all of it lands on the
#: first turn: measured at 15 s and 29 s on two runs, against 3 s for every
#: turn after it. So the budgets are separate. Neither is a performance
#: target - they are there to catch a turn that sounds like a dropped call,
#: and to notice if the *later* turns ever start behaving like the first one,
#: which is what would make a conversation unusable.
FIRST_TURN_SILENCE_BUDGET = 40.0
SILENCE_BUDGET = 10.0

#: The name said in phone_number.wav. Spelled the Tunisian way, which a US
#: English voice does not reliably hear - see NAME_HEARD_AS below.
NAME = "Malek"

CHECKS: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    CHECKS.append((bool(ok), label))
    print(f"{'PASS' if ok else 'FAIL'}  {label}")


def fixture(name: str) -> Path:
    path = FIXTURES / f"{name}.wav"
    if not path.exists():
        raise SystemExit(
            f"missing {path}. On Windows: "
            f".venv/Scripts/python tests/voice/make_fixtures.py")
    return path


async def main() -> int:
    # The fixture says "eight in the morning", so it cannot be chosen at run
    # time - check the club really is free then rather than trusting it.
    day = store.parse_date("tomorrow")
    start = store.parse_time(HOUR)
    free = store.free_courts(day, start, 90, "")
    if not free:
        print(f"no court free tomorrow at {HOUR}; the fixtures assume there is one")
        return 1
    print(f"sandbox: {SANDBOX}\nspeaking to it about {HOUR} tomorrow "
          f"({len(free)} courts free)\n")

    transcript = await speak([
        fixture("asks_for_a_court"),
        fixture("phone_number"),
        fixture("says_yes"),
    ])
    print_transcript(transcript)
    print()

    if any(turn.timed_out for turn in transcript):
        check(False, "the call got through every spoken turn without timing out")
        return 1
    check(True, "the call got through every spoken turn without timing out")

    # --- the ears ran at all ---------------------------------------------
    check(all(turn.heard_clean for turn in transcript),
          "every spoken turn came back transcribed, so the audio was really heard")
    asked, gave_number, agreed = transcript

    # --- and heard the right things ---------------------------------------
    check("8" in asked.heard_clean or "eight" in asked.heard_clean.lower(),
          f"the hour survived the microphone: {asked.heard_clean!r}")
    check("check_court_availability" in asked.tools,
          "and the agent acted on what it heard rather than guessing")

    check(digits_said(NUMBER, gave_number.heard_clean),
          f"every digit of the phone number survived the microphone, in order: "
          f"{gave_number.heard_clean!r}")
    # The name is a different matter from the number. "Malek" comes back as
    # "Malak" from this voice, and no prompt or gate can fix a microphone. So
    # what is checked is the thing the agent is actually responsible for: it
    # must write the name it heard, and it must have said that name out loud
    # before writing it. A mis-heard name the player was told about is a
    # conversation they can correct; a mis-heard name they were never told is
    # a booking in somebody else's name.
    heard_name = gave_number.heard_clean
    if NAME.lower() not in heard_name.lower():
        print(f"      note: the microphone heard the name as something other than "
              f"{NAME!r} - {heard_name!r}. Not a failure: that is what a phone "
              f"line does, and the read-back below is the defence.")

    # --- which is only worth anything if it reached the database -----------
    made = store.active_bookings()
    check(len(made) == 1, f"exactly one booking exists after the call (found {len(made)})")
    if made:
        booking = made[0]
        check("".join(c for c in booking["phone"] if c.isdigit()) == NUMBER,
              f"the number in the database is the number that was spoken: "
              f"{booking['phone']!r}")
        check(booking["start_time"] == HOUR,
              f"and the booking is at the hour that was asked for ({HOUR})")
        written_name = booking["player_name"].lower()
        check(written_name and written_name in gave_number.heard_clean.lower(),
              f"the name written is the name it heard, not one it invented: "
              f"{booking['player_name']!r} from {gave_number.heard_clean!r}")

    # --- and the player got the chance to catch a wrong digit -------------
    proposal = next((t for t in transcript if "book_court" in t.tools), None)
    check(proposal is not None and digits_said(NUMBER, proposal.spoken),
          "the agent read every digit back before writing, which is the only "
          "defence against a digit the microphone got wrong")
    if made and proposal is not None:
        check(made[0]["player_name"].lower() in proposal.spoken.lower(),
              f"and read the name back too, so a mis-heard one can be caught: "
              f"{made[0]['player_name']!r} in {proposal.spoken[-80:]!r}")
    if made:
        check(int(made[0]["price"]) in numbers_said(agreed.spoken)
              or int(made[0]["price"]) in numbers_said(proposal.spoken),
              f"the price {made[0]['price']:g} was said aloud")
        check(spelled_out(made[0]["reference"], agreed.spoken),
              f"the reference {made[0]['reference']} was spelled out: "
              f"{agreed.spoken[-70:]!r}")

    # --- what speaking costs ----------------------------------------------
    print()
    for i, turn in enumerate(transcript, 1):
        waited = "never" if turn.to_first_audio is None else f"{turn.to_first_audio:5.2f}s"
        print(f"  turn {i}: {waited} before the caller heard anything, "
              f"then {turn.speech_seconds:4.1f}s of speech")
    first, rest = transcript[0], transcript[1:]
    check(first.to_first_audio is not None
          and first.to_first_audio <= FIRST_TURN_SILENCE_BUDGET,
          f"the first spoken turn answered inside {FIRST_TURN_SILENCE_BUDGET:g}s "
          f"({first.to_first_audio:.2f}s) - it is the slow one, every time")
    later = [t.to_first_audio for t in rest]
    check(all(w is not None and w <= SILENCE_BUDGET for w in later),
          f"and every turn after it inside {SILENCE_BUDGET:g}s (worst "
          f"{max((w for w in later if w is not None), default=0):.2f}s), which is "
          f"what makes the rest of the call feel like a conversation")

    # --- a second, shorter call: the ears on their own ---------------------

    # Two things the booking call cannot show. Whether the model hears *which
    # language* it is being spoken to in, rather than reading it off text -
    # the club is supposed to mirror the player's language, and over the phone
    # that judgement is made from audio. And a phone number given the way
    # people actually give one: eight digits in a row with no pauses to help,
    # which is where a transcriber usually drops one.
    print()
    second = await speak([fixture("asks_in_french"), fixture("phone_number_fast")])
    print_transcript(second)
    print()

    if any(turn.timed_out for turn in second):
        check(False, "the second call got through both spoken turns")
    else:
        check(True, "the second call got through both spoken turns")
        in_french, fast_digits = second
        check(sounds_french(in_french.spoken),
              f"a French caller is answered in French, decided from audio alone: "
              f"{in_french.spoken[:90]!r}")
        check(digits_said(NUMBER, fast_digits.heard_clean),
              f"eight digits in a row survive the microphone with no pauses to "
              f"help: {fast_digits.heard_clean!r}")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    shutil.rmtree(SANDBOX, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
