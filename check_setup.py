"""Verify the ADK install and the AI Studio key before you talk to the agent.

Run:  .venv/Scripts/python.exe check_setup.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv(ROOT / "padel_cx" / ".env")

    import google.adk

    print(f"ADK                 {google.adk.__version__}")
    print(f"Python              {sys.version.split()[0]}")

    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not key:
        print("GOOGLE_API_KEY      MISSING - paste your AI Studio key into padel_cx/.env")
        return 1
    print(f"GOOGLE_API_KEY      set ({key[:4]}...{key[-4:]}, {len(key)} chars)")
    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "FALSE").upper() not in {"FALSE", "0"}:
        print("GOOGLE_GENAI_USE_VERTEXAI should be FALSE to use the AI Studio key")
        return 1

    from padel_cx.agent import root_agent

    print(f"agent               {root_agent.name} with {len(root_agent.tools)} tools")
    print(f"text model          {root_agent.canonical_model.model}")
    print(f"voice model         {root_agent.canonical_live_model.model}")

    from google import genai

    client = genai.Client(api_key=key)
    try:
        reply = client.models.generate_content(
            model=root_agent.canonical_model.model,
            contents="Reply with the single word: ready",
        )
        print(f"live API call       OK -> {reply.text.strip()[:40]}")
    except Exception as exc:  # noqa: BLE001 - we want the raw reason on screen
        print(f"live API call       FAILED -> {type(exc).__name__}: {exc}")
        return 1

    names = [m.name.split("/")[-1] for m in client.models.list()]
    live = [n for n in names if "live" in n or "native-audio" in n]
    print(f"models on this key  {len(names)} total, {len(live)} live/audio capable")
    missing = [
        m for m in (root_agent.canonical_model.model, root_agent.canonical_live_model.model)
        if m not in names
    ]
    if missing:
        print(f"NOTE                not on this key: {', '.join(missing)}")
        print("                    pick one of: " + ", ".join(live[:6]))
    print()
    print("All good. Start the agent with:  adk web .  (from this folder, venv active)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
