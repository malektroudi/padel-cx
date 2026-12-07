"""Run the agent with a session store that survives a dropped call.

`adk web .` keeps sessions in memory. That is fine for poking at the agent and
wrong for a phone line, because of where the confirmation gate keeps its state.

The gate records what the player was asked to agree to in session state, and
counts their utterances from the session's own events. Lose the session and you
lose both: the player said "yes, book it", the line dropped, they ring back,
and the agent asks them to confirm the same booking again - or, worse, has no
idea a booking was ever discussed. On Cloud Run that is not an edge case. The
default request timeout cuts a WebSocket at five minutes, scaling down
terminates live connections, and session affinity is best-effort.

So this is the way to run it. Same dev UI as `adk web .`, with the sessions on
disk, which is one flag nobody has to remember:

    .venv/Scripts/python serve.py            # http://127.0.0.1:8000

ADK's own equivalent, if you would rather use the CLI, is

    adk web . --session_service_uri sqlite+aiosqlite:///data/sessions.db

and note the driver: ADK's own `--help` suggests `sqlite://`, which fails with
"resolves to a synchronous driver". It wants `sqlite+aiosqlite://`.

The bookings database is separate and always was: `data/padel.db` holds what the
club sold, `data/sessions.db` holds half-finished conversations.
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from google.adk.cli.fast_api import get_fast_api_app

HERE = Path(__file__).resolve().parent
SESSIONS = Path(os.environ.get("PADEL_SESSION_DB") or HERE / "data" / "sessions.db")

#: Three slashes then an absolute path. aiosqlite, not the default sqlite
#: driver, because ADK's session service needs an async one.
SESSION_URI = f"sqlite+aiosqlite:///{SESSIONS.as_posix()}"


def build_app():
    """The dev UI, with conversations that outlive their connection."""
    SESSIONS.parent.mkdir(parents=True, exist_ok=True)
    return get_fast_api_app(agents_dir=str(HERE), web=True,
                            session_service_uri=SESSION_URI)


def main() -> None:
    host = os.environ.get("PADEL_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"sessions: {SESSIONS}")
    print(f"dev UI  : http://{host}:{port}")
    uvicorn.run(build_app(), host=host, port=port)


if __name__ == "__main__":
    main()
