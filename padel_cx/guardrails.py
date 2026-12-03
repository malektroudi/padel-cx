"""A write gate that does not depend on the model following its instructions.

The prompt tells the agent to read a booking back and wait for a yes. During
testing it did not always obey: given name, phone, date and time in one breath
it went straight to ``book_court``. A prompt is a request, not a guarantee, so
confirmation is enforced here instead.

``require_confirmation`` is a ``before_tool_callback``. The first time a write
tool is called it returns a ``confirmation_required`` response carrying a
read-back sentence, and records a fingerprint of what was about to be written.
The tool itself never runs. The same call is allowed through only when:

* the fingerprint matches what was proposed - so the agent cannot quietly
  change the court, the time, the price, the name or the phone number between
  asking and writing; and
* the player has spoken exactly once since the read-back - so the model can
  neither propose and confirm without the player saying anything, nor write
  something five turns later that the player already refused.

A call that is missing a detail the booking cannot do without is refused before
any of that, and leaves the state untouched. It is not a proposal: a read-back
with a hole where the start time should be is not something a player can agree
to, and banking a fingerprint against one spends their "yes" on a booking that
could never have been written - after which the corrected call is a new
proposal and they get asked a second time. That happened.

Counting the player's own utterances is the only measure that holds in both
modes. An earlier version counted invocations, which works in text and is
meaningless on the phone: a whole live call is a single invocation, so the
gate could never be satisfied and a voice booking was impossible.

Read-only tools are untouched: availability, prices and club info stay free.

ADK also ships ``tool_context.request_confirmation`` for human-in-the-loop
approvals, but that expects a client UI to answer. On a phone call the
confirmation *is* the conversation, so the gate lives in session state.
"""

from __future__ import annotations

import hashlib
from typing import Any

from google.adk.tools import BaseTool, ToolContext

from . import store

#: Tools that change the world. Everything else is read-only.
WRITE_TOOLS = {
    "book_court",
    "book_private_training",
    "book_group_session",
    "cancel_booking",
    "reschedule_booking",
}

#: The arguments that make two write calls "the same booking". Chosen so that
#: harmless rewording ("tomorrow" -> "2026-11-28") does not force a second ask,
#: while a changed court, time or price does.
IDENTITY_ARGS: dict[str, tuple[str, ...]] = {
    "book_court": ("date_text", "time_text", "duration_minutes", "court_id",
                   "player_name", "phone", "players"),
    "book_private_training": ("date_text", "time_text", "duration_minutes", "coach_name",
                              "player_name", "phone", "players"),
    "book_group_session": ("session_id", "date_text", "player_name", "phone", "players"),
    "cancel_booking": ("reference",),
    "reschedule_booking": ("reference", "date_text", "time_text"),
}


#: Without these a write is not a proposal, it is a sentence with a hole in it.
#: Duration and player count are left out on purpose: both have a real default
#: the tool applies, so leaving them off changes nothing the player would hear.
REQUIRED_ARGS: dict[str, tuple[str, ...]] = {
    "book_court": ("date_text", "time_text", "player_name", "phone"),
    "book_private_training": ("date_text", "time_text", "coach_name",
                              "player_name", "phone"),
    "book_group_session": ("session_id", "date_text", "player_name", "phone"),
    "cancel_booking": ("reference",),
    "reschedule_booking": ("reference", "date_text", "time_text"),
}

#: how to ask the player for each of them
ARG_NAMES = {
    "date_text": "the date", "time_text": "the start time",
    "player_name": "the name for the booking", "phone": "a phone number",
    "coach_name": "which coach", "session_id": "which session",
    "reference": "the booking reference",
}


def missing_details(tool_name: str, args: dict[str, Any]) -> list[str]:
    """Which details this write needs and does not have."""
    return [name for name in REQUIRED_ARGS.get(tool_name, ())
            if not str(args.get(name) or "").strip()]


def _spoken_and(items: list[str]) -> str:
    """["the date", "the start time"] -> "the date and the start time"."""
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _normalise(name: str, value: Any) -> str:
    """Resolve what the player said into what it means, so the key is semantic."""
    if value in (None, "", 0):
        return ""
    text = str(value).strip().lower()
    try:
        if name == "date_text":
            return store.parse_date(text).isoformat()
        if name == "time_text":
            return store.hhmm(store.parse_time(text))
        if name == "duration_minutes":
            return str(int(value))
        if name == "coach_name":
            return store.find_coach(text)["id"]
        if name == "session_id":
            return store.find_clinic(text)["id"]
        if name == "court_id":
            return store.find_court(text)["id"]
        if name == "phone":
            # spacing is cosmetic; the digits are the booking
            return "".join(ch for ch in text if ch.isdigit())
        if name == "player_name":
            return " ".join(text.split())
        if name == "players":
            return str(int(value))
    except Exception:  # noqa: BLE001 - an unparsable value is still a key
        return text
    return text


def heard_from_player(tool_context: Any) -> int:
    """How many times the player has spoken in this conversation.

    Read from the session's own events rather than from any counter of ours.
    In text mode one message is one user event; in a live call one utterance is
    one user event. Invocations differ wildly between the two - the entire
    phone call is one - but what the player said is the same thing in both.
    """
    session = getattr(tool_context, "session", None)
    events = getattr(session, "events", None) or []
    return sum(1 for event in events
               if getattr(event, "author", "") == "user" and not getattr(event, "partial", False))


def _spoken_phone(phone: str) -> str:
    """Digits grouped so they can be read back one group at a time."""
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) == 8:
        return f"{digits[:2]} {digits[2:5]} {digits[5:]}"
    return " ".join(digits[i:i + 3] for i in range(0, len(digits), 3)) or str(phone)


def fingerprint(tool_name: str, args: dict[str, Any]) -> str:
    parts = [tool_name] + [
        f"{key}={_normalise(key, args.get(key))}" for key in IDENTITY_ARGS.get(tool_name, ())
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _who(args: dict[str, Any]) -> str:
    """The name and number the booking will carry, so the player hears them."""
    name = str(args.get("player_name") or "").strip()
    phone = _spoken_phone(args.get("phone") or "")
    if name and phone:
        return f", for {name} on {phone}"
    return f", for {name}" if name else ""


def _court_for(args: dict[str, Any], minutes: int) -> dict[str, Any]:
    """The court this booking will take, so the read-back can name and price it.

    A court the player named is theirs. Otherwise the club hands them the
    cheapest one free at that hour, and the read-back has to quote *that*
    court: the player is agreeing to a price, and "the cheapest free court"
    with no number is not a price.
    """
    court_id = str(args.get("court_id") or "")
    if court_id:
        return store.find_court(court_id)
    # No surface filter here, deliberately: no write tool takes one, so asking
    # for one would quote a court the booking would not have picked.
    day = store.parse_date(str(args.get("date_text", "")))
    start = store.parse_time(str(args.get("time_text", "")))
    court = store.cheapest_free_court(day, start, minutes)
    # Nothing free: the write is about to fail anyway, so quote the cheapest
    # court the club has rather than let the read-back blow up mid-call.
    return court or min(store.courts(), key=lambda c: c["price_per_hour"])


def _read_back(tool_name: str, args: dict[str, Any]) -> str:
    """The sentence the agent must say before the write is allowed."""
    currency = store.settings()["currency"]
    try:
        if tool_name == "cancel_booking":
            booking = store.get_booking(str(args.get("reference", "")))
            if booking:
                day = store.spoken_date(store.parse_date(booking["date"]))
                hours = store.settings()["cancellation_hours"]
                cost = (f", which is inside the {hours}-hour window so it is charged in full "
                        f"({booking['price']:g} {currency})"
                        if store.cancellation_is_late(booking) else ", at no charge")
                return (f"cancel {booking['reference']}, {booking['kind'].replace('_', ' ')} on {day} "
                        f"at {booking['start_time']}{cost}")
            return f"cancel {args.get('reference')}"

        if tool_name == "reschedule_booking":
            booking = store.get_booking(str(args.get("reference", "")))
            day = store.spoken_date(store.parse_date(args.get("date_text") or (booking or {}).get("date", "")))
            return f"move {args.get('reference')} to {day} at {_normalise('time_text', args.get('time_text'))}"

        day = store.spoken_date(store.parse_date(str(args.get("date_text", ""))))

        if tool_name == "book_group_session":
            clinic = store.find_clinic(str(args.get("session_id", "")))
            seats = int(args.get("players") or 1)
            total = clinic["price_per_player"] * seats
            return (f"{seats} seat(s) in {clinic['title']} on {day} at {clinic['start_time']}, "
                    f"{total:g} {currency}{_who(args)}")

        minutes = int(args.get("duration_minutes") or (90 if tool_name == "book_court" else 60))
        start = _normalise("time_text", args.get("time_text"))
        who = _who(args)

        if tool_name == "book_private_training":
            coach = store.find_coach(str(args.get("coach_name", "")))
            lesson = coach["price_per_hour"] * minutes / 60
            total = lesson + store.price_for(_court_for(args, minutes), minutes)
            return (f"a {minutes}-minute lesson with {coach['name']} on {day} at {start}, "
                    f"{total:g} {currency} including the court{who}")

        court = _court_for(args, minutes)
        price = store.price_for(court, minutes)
        return (f"{court['name']} on {day} at {start} for {minutes} minutes, "
                f"{price:g} {currency}{who}")
    except Exception:  # noqa: BLE001 - never let the read-back crash a call
        return "this booking"


def require_confirmation(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
    """Block an unconfirmed write. Returning None lets the tool run."""
    if tool.name not in WRITE_TOOLS:
        return None

    # A call that could not be written is not a proposal. Refuse it here,
    # before the state is touched at all: an incomplete call must neither
    # create a proposal the player cannot check nor destroy a good one that is
    # already waiting for their answer.
    missing = missing_details(tool.name, args)
    if missing:
        wanted = _spoken_and([ARG_NAMES.get(name, name) for name in missing])
        return {
            "status": "missing_details",
            "summary": (f"NOT BOOKED, and not proposed either: {tool.name} needs "
                        f"{wanted}. Nothing was said to the player and nothing is "
                        f"waiting on their answer. Ask them for what is missing, or "
                        f"call {tool.name} again with every detail filled in - do not "
                        f"read a booking back until you have them all."),
            "missing": missing,
        }

    heard = heard_from_player(tool_context)
    key = fingerprint(tool.name, args)
    pending = tool_context.state.get("pending_write") or {}
    same_request = pending.get("fingerprint") == key
    # The answer to a read-back is the next thing the player says. Nothing said
    # since means the model is confirming on their behalf; several things said
    # since means the conversation moved on, and they may well have refused.
    answered_now = heard == int(pending.get("heard", -99)) + 1

    if same_request and answered_now:
        tool_context.state["pending_write"] = None
        tool_context.state["confirmed_write_count"] = int(tool_context.state.get("confirmed_write_count", 0)) + 1
        return None

    read_back = _read_back(tool.name, args)
    tool_context.state["pending_write"] = {
        "fingerprint": key,
        "invocation_id": tool_context.invocation_id,
        "heard": heard,
        "tool": tool.name,
        "read_back": read_back,
    }
    verb = "cancel" if tool.name == "cancel_booking" else "move" if tool.name == "reschedule_booking" else "book"
    return {
        "status": "confirmation_required",
        "summary": (f"NOT BOOKED. Nothing has been written and there is no reference. "
                    f"Do not tell the player it is done. Say this back to them and wait for "
                    f"a clear yes: \"{read_back}\". Then call {tool.name} "
                    f"again with the same arguments. If you get this answer a second time, "
                    f"it is still not booked: say the sentence again, do not invent an "
                    f"outcome."),
        "read_back": read_back,
        "verb": verb,
    }
