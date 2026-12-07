"""Does the player's yes survive the line dropping?

The confirmation gate keeps two things outside itself: what the player was
asked to agree to, in session state, and how many times they have spoken, from
the session's own events. Both live in whatever session service ADK was given,
and ADK's default keeps them in memory.

So with the default, a dropped connection is a lost booking in the most
annoying way available: the player said "yes, book it", the line went, they
ring back, and the agent either asks them to confirm the same thing again or
has no idea a booking was ever discussed. On Cloud Run that is not an edge
case - the default request timeout cuts a WebSocket at five minutes, and
scaling down kills live connections.

`serve.py` runs the agent with the sessions on disk. This checks that doing so
actually fixes the thing it claims to: the proposal survives, the utterance
count survives, and - the part that matters - the gate still lets the write
through when the player's yes arrives on the second connection.

No key and no model: the gate is a plain callback, and ADK's session services
are plain storage.

Run:  .venv/Scripts/python tests/test_session_persistence.py
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SANDBOX = Path(tempfile.mkdtemp(prefix="padel-sessions-"))
shutil.copy(ROOT / "data" / "club.json", SANDBOX / "club.json")
os.environ["PADEL_DATA_DIR"] = str(SANDBOX)

from google.adk.events import Event, EventActions  # noqa: E402
from google.adk.sessions import DatabaseSessionService, InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from padel_cx import guardrails, store  # noqa: E402

APP = "padel_cx"
USER = "caller-98111222"

CHECKS: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    CHECKS.append((bool(ok), label))
    print(f"{'PASS' if ok else 'FAIL'}  {label}")


class FakeTool:
    def __init__(self, name: str) -> None:
        self.name = name


class Restored:
    """A tool context built from a session read back off disk.

    This is the shape the gate actually sees: `state` is the session's state
    and `session` is the session, so both of the things it depends on come from
    storage rather than from the test.
    """

    def __init__(self, session) -> None:
        self.state = dict(session.state)
        self.session = session
        self.invocation_id = "after-the-reconnect"


def a_free_court(minutes: int = 90) -> tuple[dict, str]:
    """A court and hour that really are free tomorrow - never a hardcoded one."""
    day = store.parse_date("tomorrow")
    for slot in store.slot_range(day, minutes):
        if store.is_past(day, slot):
            continue
        free = store.free_courts(day, slot, minutes, "")
        if free:
            return free[0], store.hhmm(slot)
    raise AssertionError("no court free tomorrow")


async def said(service, session, text: str):
    """The player says something."""
    await service.append_event(session, Event(
        author="user",
        content=types.Content(role="user", parts=[types.Part(text=text)])))


async def remembered(service, session, state: dict):
    """The agent records what it just proposed."""
    await service.append_event(session, Event(
        author=APP, actions=EventActions(state_delta=state)))


async def main() -> int:
    court, hour = a_free_court()
    args = dict(date_text="tomorrow", time_text=hour, duration_minutes=90,
                court_id=court["id"], player_name="Malek", phone="98111222",
                players=2)
    print(f"sandbox: {SANDBOX}\nproposing {court['name']} at {hour} tomorrow\n")

    # --- the first connection: the agent reads the booking back ------------
    db = SANDBOX / "sessions.db"
    uri = f"sqlite+aiosqlite:///{db.as_posix()}"
    first = DatabaseSessionService(db_url=uri)
    session = await first.create_session(app_name=APP, user_id=USER)
    await said(first, session, "a court tomorrow please")

    proposing = Restored(session)
    held = guardrails.require_confirmation(FakeTool("book_court"), args, proposing)
    check(held is not None and held["status"] == "confirmation_required",
          "the first call is held and read back, as always")
    await remembered(first, session, {"pending_write": proposing.state["pending_write"]})
    check(db.exists() and db.stat().st_size > 0,
          f"the proposal was written to disk ({db.stat().st_size // 1024} KB)")

    # --- the line drops. A new service, as a new process would build -------
    second = DatabaseSessionService(db_url=uri)
    back = await second.get_session(app_name=APP, user_id=USER, session_id=session.id)
    check(back is not None, "the conversation is still there after the call dropped")

    pending = (back.state or {}).get("pending_write") if back else None
    check(bool(pending), "and so is what the player was asked to agree to")
    check(pending and pending.get("read_back") == held["read_back"],
          f"word for word, so they are not asked to agree to something else: "
          f"{(pending or {}).get('read_back')!r}")
    check(guardrails.heard_from_player(Restored(back)) == 1,
          "and their one utterance is still counted, which the gate's "
          "arithmetic depends on")

    # --- they ring back and say yes ---------------------------------------
    await said(second, back, "yes, that's right, book it")
    answering = Restored(back)
    allowed = guardrails.require_confirmation(FakeTool("book_court"), args, answering)
    check(allowed is None,
          "the yes on the second connection books it - the player is not asked "
          "to confirm the same booking twice")

    # --- and the same call on the default service loses everything ---------
    forgetful = InMemorySessionService()
    lost = await forgetful.create_session(app_name=APP, user_id=USER)
    await said(forgetful, lost, "a court tomorrow please")
    proposing_again = Restored(lost)
    guardrails.require_confirmation(FakeTool("book_court"), args, proposing_again)

    reconnected = InMemorySessionService()          # what a restart gives you
    gone = await reconnected.get_session(app_name=APP, user_id=USER, session_id=lost.id)
    check(gone is None,
          "with the in-memory default the conversation is gone entirely, which "
          "is why serve.py exists")

    failed = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("failed: " + "; ".join(failed))
    shutil.rmtree(SANDBOX, ignore_errors=True)
    return 1 if failed else 0


def test_session_persistence() -> None:
    assert asyncio.run(main()) == 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
