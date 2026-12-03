"""Read a spoken sentence the way the caller sitting at the other end would.

The voice suite asks things like "was the price said aloud?" and "was the
reference spelled out?" of a transcript. Those questions are harder than they
look: the agent says "forty five dinars", not "45", and a read-back that ends
in a digit ends in "two?", which is not the word "two".

Getting one of them subtly wrong is a false pass - a check that looks green on
a transcript no caller could have used. So they live here, as plain functions
over strings, and ``tests/test_spoken.py`` runs them in CI with no key and no
model. The bugs these fixed were both found by a live call, which is an
expensive way to find a parsing mistake.
"""

from __future__ import annotations

import re

SPOKEN_DIGITS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def words_of(spoken: str) -> list[str]:
    """The sentence as bare words, with every mark dropped.

    Splitting on spaces and commas alone leaves "two?" at the end of a
    question, and "two?" is not the word "two" - which silently broke the
    phone-number check on the one run where the agent happened to end its
    read-back with a digit.
    """
    return [w for w in re.split(r"[^a-z0-9]+", spoken.lower()) if w]


def as_digits(spoken: str) -> str:
    """The spoken sentence with number words turned back into digits."""
    return "".join(SPOKEN_DIGITS.get(word, word) for word in words_of(spoken))


#: enough of English to read a price off a sentence
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
                "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
                "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
                "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
                "seventy": 70, "eighty": 80, "ninety": 90}


def numbers_said(spoken: str) -> set[int]:
    """Every number the sentence mentions, written or spoken.

    The agent says "forty five dinars", not "45 dinars", so a check that the
    price was said aloud has to read both. It covers what a price needs -
    digits, "forty five", "one hundred", "a hundred and fifteen" - and leaves
    a spoken digit string ("nine eight, one one one") as the separate small
    numbers it is.
    """
    found: set[int] = set()
    parts = words_of(spoken)
    i = 0
    while i < len(parts):
        token = parts[i]
        if token.isdigit():
            found.add(int(token))
            i += 1
            continue
        value = NUMBER_WORDS.get(token)
        if value is None:
            i += 1
            continue

        def word_at(offset: int) -> int | None:
            ahead = parts[i + offset] if i + offset < len(parts) else ""
            return NUMBER_WORDS.get(ahead)

        if (parts[i + 1] if i + 1 < len(parts) else "") == "hundred":
            value *= 100
            i += 1
            if (parts[i + 1] if i + 1 < len(parts) else "") == "and":
                i += 1
            rest = word_at(1)
            if rest is not None and rest < 100:
                value += rest
                i += 1
                ones = word_at(1)        # "a hundred and twenty five"
                if rest >= 20 and rest % 10 == 0 and ones is not None and ones < 10:
                    value += ones
                    i += 1
        elif value >= 20 and value % 10 == 0:
            ones = word_at(1)            # "forty five"
            if ones is not None and ones < 10:
                value += ones
                i += 1
        found.add(value)
        i += 1
    return found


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


#: Words common in the club's French replies and rare in its English ones.
#: The agent mirrors the player's language, and from audio that means it has to
#: hear *which* language before it can answer in it.
#: Unaccented and unhyphenated, on purpose: words_of() splits on anything that
#: is not a letter or a digit, so an accent is a word boundary and "reserver"
#: is what survives of "réserver", "ce" of "est-ce". Listing the accented or
#: hyphenated spellings too would look thorough and match nothing.
FRENCH_MARKERS = (
    "bonjour", "bonsoir", "merci", "terrain", "terrains", "reserver",
    "reservation", "heures", "demain", "votre", "vous", "nous", "avons",
    "dinars", "minutes", "voulez", "souhaitez", "disponibles", "prix",
    "je", "oui", "pour", "avec", "une", "des", "du", "est", "ce",
)
ENGLISH_GIVEAWAYS = ("the ", "your ", "would you", "shall i", "we have", "booking")


def sounds_french(spoken: str) -> bool:
    """Was this answered in French rather than English?

    A word count, not a language model: at least three French markers and no
    English giveaway. It only has to separate this agent's French replies from
    its English ones, and `tests/test_spoken.py` pins it to real examples of
    both so it cannot quietly start answering yes to everything.
    """
    text = " " + " ".join(words_of(spoken)) + " "
    hits = sum(1 for word in FRENCH_MARKERS if f" {word} " in text)
    english = any(giveaway in spoken.lower() for giveaway in ENGLISH_GIVEAWAYS)
    return hits >= 3 and not english
