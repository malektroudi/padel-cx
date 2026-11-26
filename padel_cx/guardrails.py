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
  change the court, the time or the price between asking and writing; and
* it arrives in a *later* invocation - so the model cannot propose and confirm
  inside one turn without the player ever speaking.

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
    "book_court": ("date_text", "time_text", "duration_minutes", "court_id"),
    "book_private_training": ("date_text", "time_text", "duration_minutes", "coach_name"),
    "book_group_session": ("session_id", "date_text"),
    "cancel_booking": ("reference",),
    "reschedule_booking": ("reference", "date_text", "time_text"),
}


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
    except Exception:  # noqa: BLE001 - an unparsable value is still a key
        return text
    return text


def fingerprint(tool_name: str, args: dict[str, Any]) -> str:
    parts = [tool_name] + [
        f"{key}={_normalise(key, args.get(key))}" for key in IDENTITY_ARGS.get(tool_name, ())
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _read_back(tool_name: str, args: dict[str, Any]) -> str:
    """The sentence the agent must say before the write is allowed."""
    currency = store.settings()["currency"]
    try:
        if tool_name == "cancel_booking":
            booking = store.get_booking(str(args.get("reference", "")))
            if booking:
                day = store.spoken_date(store.parse_date(booking["date"]))
                return (f"cancel {booking['reference']}, {booking['kind'].replace('_', ' ')} on {day} "
                        f"at {booking['start_time']}")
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
                    f"{total:g} {currency}")

        minutes = int(args.get("duration_minutes") or (90 if tool_name == "book_court" else 60))
        start = _normalise("time_text", args.get("time_text"))

        if tool_name == "book_private_training":
            coach = store.find_coach(str(args.get("coach_name", "")))
            lesson = coach["price_per_hour"] * minutes / 60
            cheapest = min(store.courts(), key=lambda c: c["price_per_hour"])
            total = lesson + store.price_for(cheapest, minutes)
            return (f"a {minutes}-minute lesson with {coach['name']} on {day} at {start}, "
                    f"about {total:g} {currency} including the court")

        court_id = str(args.get("court_id") or "")
        court = store.find_court(court_id) if court_id else None
        where = court["name"] if court else "the cheapest free court"
        price = store.price_for(court, minutes) if court else None
        cost = f", {price:g} {currency}" if price is not None else ""
        return f"{where} on {day} at {start} for {minutes} minutes{cost}"
    except Exception:  # noqa: BLE001 - never let the read-back crash a call
        return "this booking"


def require_confirmation(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
    """Block an unconfirmed write. Returning None lets the tool run."""
    if tool.name not in WRITE_TOOLS:
        return None

    key = fingerprint(tool.name, args)
    pending = tool_context.state.get("pending_write") or {}
    same_request = pending.get("fingerprint") == key
    later_turn = pending.get("invocation_id") != tool_context.invocation_id

    if same_request and later_turn:
        tool_context.state["pending_write"] = None
        tool_context.state["confirmed_write_count"] = int(tool_context.state.get("confirmed_write_count", 0)) + 1
        return None

    tool_context.state["pending_write"] = {
        "fingerprint": key,
        "invocation_id": tool_context.invocation_id,
        "tool": tool.name,
        "read_back": _read_back(tool.name, args),
    }
    verb = "cancel" if tool.name == "cancel_booking" else "move" if tool.name == "reschedule_booking" else "book"
    return {
        "status": "confirmation_required",
        "summary": (f"Not written yet. Say this back to the player and wait for a clear yes: "
                    f"\"{_read_back(tool.name, args)}\". Call {tool.name} again with the same arguments "
                    f"only after they agree."),
        "read_back": _read_back(tool.name, args),
        "verb": verb,
    }
