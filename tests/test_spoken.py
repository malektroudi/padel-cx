"""Can the voice suite actually hear? Checked without a key or a phone call.

The voice suite's checks are only as good as its ears. Twice now a check has
passed on a transcript no caller could have used, because reading a spoken
sentence is harder than it looks:

* "nine eight, one one one, two two two?" ends in "two?", not "two", so a
  phone-number check that split on spaces and commas quietly found seven
  digits and called it eight.
* the agent says "forty five dinars", never "45", so a price check that looked
  for digits passed only on the runs where it happened to say the number.
* "P, D, L, dash, R, A, M, A, B, eight" is a *wrong* reference for PDL-RMAB8 -
  one extra letter, and the caller writes down something the club never
  issued - but an in-order subsequence walk says every character is present.

Each of those cost a live call to find, which is an expensive way to find a
parsing mistake. They are plain functions over strings, so they belong here.

Run:  .venv/Scripts/python.exe tests/test_spoken.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.voice.spoken import (  # noqa: E402
    as_digits, digits_said, numbers_said, sounds_french, spelled_out, spelled_runs,
    words_of)

CHECKS: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    CHECKS.append((bool(ok), label))
    print(f"{'PASS' if ok else 'FAIL'}  {label}")


def main() -> int:
    # --- punctuation is not part of a word --------------------------------

    ending_in_a_digit = ("Alright, Malek, your phone number is nine eight, "
                         "one one one, two two two? Is that correct?")
    check(digits_said("98111222", ending_in_a_digit),
          "a phone number read back at the end of a question is still heard")
    check(words_of("two two two?")[-1] == "two",
          "a trailing question mark does not make a new word")
    check(as_digits("oh nine, eight eight") == "0988",
          '"oh" is a zero, the way people say numbers')

    # --- and a digit that was not said must not be heard ------------------

    check(not digits_said("98111222", "nine eight, one one, two two two"),
          "a dropped digit fails, so the read-back check can catch a bad one")
    check(not digits_said("98111222", "nine eight, one one one, two two"),
          "and so does a truncated one")
    check(digits_said("98111222", "the number I have is nine eight one one one "
                                  "two two two, is that right"),
          "but ordinary words around the digits do not break it")

    # --- a price is said in words ----------------------------------------

    check(45 in numbers_said("The price is forty five dinars."),
          '"forty five dinars" is a price of 45')
    check(45 in numbers_said("That comes to 45 TND."),
          "and so is 45 written out")
    check(115 in numbers_said("one hundred and fifteen dinars"),
          '"one hundred and fifteen" is 115')
    check(100 in numbers_said("a hundred dinars, including the court"),
          '"a hundred" is 100')
    check(125 in numbers_said("one hundred and twenty five dinars"),
          '"one hundred and twenty five" is 125')
    check(90 in numbers_said("ninety minutes") and 60 in numbers_said("sixty"),
          "a bare ten is itself, not the start of something longer")

    # --- without hearing prices that were never said ----------------------

    check(45 not in numbers_said("four courts are free at five o'clock"),
          "four and five next to each other are not forty five")
    check(45 not in numbers_said("nine eight, one one one, two two two"),
          "a spoken phone number is not a price")
    check(60 not in numbers_said("your booking is for ninety minutes"),
          "and ninety is not sixty")

    # --- a reference has to be spelled, exactly ---------------------------

    right = "Your booking reference is P, D, L, dash, R, M, A, B, eight."
    wrong = "Your booking reference is P, D, L, dash, R, A, M, A, B, eight."
    check(spelled_out("PDL-RMAB8", right),
          "a reference spelled out character by character is accepted")
    check(not spelled_out("PDL-RMAB8", wrong),
          "an extra letter in the middle is rejected, even though every real "
          "character is in there somewhere")
    check(not spelled_out("PDL-RMAB8", "Your reference is PDL-RMAB8."),
          "a reference said as one word is not spelled out, which is the point "
          "of the rule")
    check(spelled_out("PDL-93NNM",
                      "and your booking reference is P, D, L, dash, nine, three, N, N, M."),
          "digits inside a reference are spoken as words and still count")
    check(spelled_out("PDL-RMAB8", "reference: p. d. l. dash r. m. a. b. eight."),
          "full stops between the characters are fine too")

    # --- and prose must never look like spelling --------------------------

    check(spelled_runs("I have a court free at eight") == ["I", "A", "8"],
          "every word ends a spelled run, so prose yields only stray single "
          "characters, never a reference-length one")
    check(max((len(r) for r in spelled_runs(
              "Yes, I have a court free at eight, and one at nine")), default=0) < 3,
          "and no run in an ordinary sentence is long enough to be a reference")
    check(not spelled_out("ACE", "a court, exactly"),
          "the first letters of three words are not a spelled reference")

    # --- and which language the agent answered in -------------------------

    # The club mirrors the player's language. Over audio that means hearing
    # which language it is before answering, so the voice suite checks the
    # reply a French caller gets - and this is the word count it checks with,
    # pinned here to real replies of both kinds so it cannot quietly start
    # saying yes to everything.
    french = ("Bonjour, nous avons cinq terrains libres demain a huit heures du "
              "matin, a partir de 45 dinars pour 90 minutes. Quel est votre nom?")
    english = ("Good morning. We have 5 courts free tomorrow at 8 in the morning, "
               "starting from 45 dinars for 90 minutes. What name should I put on "
               "the booking?")
    check(sounds_french(french), "a real French reply is recognised as French")
    check(not sounds_french(english), "and a real English one is not")
    check(not sounds_french("Oui."),
          "one French word is not a French reply, so a stray oui cannot pass it")
    check(not sounds_french(""), "and neither is silence")

    failures = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failures)}/{len(CHECKS)} checks passed")
    if failures:
        print("failed: " + "; ".join(failures))
    return 1 if failures else 0


def test_spoken() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
