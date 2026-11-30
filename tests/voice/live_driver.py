"""Drive a real live (voice) session and write down what happened.

The text evals talk to the agent through ``run_async``. Voice is a different
code path: a bidirectional socket, audio out, transcription back, and an
invocation lifecycle of its own. The confirmation gate counts turns using
``before_agent_callback``, so "does that callback fire once per spoken turn?"
is not a question the text suite can answer - and the whole no-booking-without-
a-yes guarantee rests on it.

This driver opens one live session, speaks the caller's turns into it, and
returns a transcript: per turn, the tools the agent called, what it said aloud
(from the model's own output transcription), and how much audio came back.

Caller turns are sent as text on the live queue rather than as synthesised
speech. That still exercises the live model, the live invocation lifecycle,
the callbacks and the gate - everything except the microphone. Sending real
audio is a separate question (how well digits survive transcription) and needs
its own fixtures.
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

# `adk web` and `adk eval` load padel_cx/.env themselves; a plain script has to.
load_dotenv(ROOT / "padel_cx" / ".env")

from google.adk.agents.live_request_queue import LiveRequestQueue  # noqa: E402
from google.adk.agents.run_config import RunConfig  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

#: A live turn can stall on a slow model; fail the turn rather than hang a suite.
TURN_TIMEOUT_SECONDS = 90


def _said_once(text: str) -> str:
    """Collapse a sentence the live API sent twice.

    It streams transcription in chunks and may then repeat a finished sentence
    as one final chunk, so a naive join says everything twice. That matters:
    a check for "did it say the price?" would pass on a transcript no caller
    ever heard.
    """
    stripped = text.strip()
    half = len(stripped) // 2
    if half > 20 and stripped[:half] == stripped[half:]:
        return stripped[:half]
    return stripped


@dataclass
class Turn:
    """One caller turn and everything the agent did in reply."""

    said: str
    tools: list[str] = field(default_factory=list)
    tool_args: list[dict] = field(default_factory=list)
    #: what each tool answered - "confirmation_required" or "success" decides
    #: whether a booking exists, and the agent must not claim otherwise
    tool_results: list[dict] = field(default_factory=list)
    #: what the model's own transcription says it spoke
    transcribed: str = ""
    #: every transcription piece as it arrived, for debugging the stream
    chunks: list[str] = field(default_factory=list)
    #: text parts, for a live model that answers in writing as well
    written: str = ""
    audio_bytes: int = 0
    timed_out: bool = False

    @property
    def spoken(self) -> str:
        """What the caller heard. The transcription is the record; text is a fallback."""
        return _said_once(self.transcribed or self.written).strip()

    def spoke_about(self, *words: str) -> bool:
        """True when every word appears in what the agent said aloud."""
        heard = self.spoken.lower()
        return all(word.lower() in heard for word in words)


async def speak(turns: list[str], model: str = "") -> list[Turn]:
    """Say each line into one live session, in order, and report what came back."""
    if model:
        os.environ["PADEL_LIVE_MODEL"] = model
    from padel_cx.agent import root_agent  # imported after the env is set

    runner = InMemoryRunner(agent=root_agent, app_name="padel_cx_voice")
    session = await runner.session_service.create_session(
        app_name="padel_cx_voice", user_id="caller")
    queue = LiveRequestQueue()
    config = RunConfig(
        response_modalities=["AUDIO"],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
    )

    transcript: list[Turn] = []
    stream = runner.run_live(user_id=session.user_id, session_id=session.id,
                             live_request_queue=queue, run_config=config)

    try:
        for line in turns:
            turn = Turn(said=line)
            transcript.append(turn)
            queue.send_content(types.Content(role="user", parts=[types.Part(text=line)]))
            try:
                await asyncio.wait_for(_collect(stream, turn), timeout=TURN_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                turn.timed_out = True
                break
    finally:
        queue.close()

    return transcript


async def _collect(stream, turn: Turn) -> None:
    """Read events until the agent finishes this turn."""
    async for event in stream:
        for call in event.get_function_calls() or []:
            turn.tools.append(call.name)
            turn.tool_args.append(dict(call.args or {}))

        for answer in event.get_function_responses() or []:
            body = answer.response if isinstance(answer.response, dict) else {}
            turn.tool_results.append({"tool": answer.name,
                                      "status": body.get("status", "?"),
                                      "summary": str(body.get("summary", ""))[:200]})

        if event.output_transcription and event.output_transcription.text:
            # The live API sends transcription in chunks and may repeat a
            # finished sentence as one final piece. Appending blindly says
            # everything twice, which would make a "did it say the price?"
            # check pass on a transcript no caller ever heard.
            chunk = event.output_transcription.text
            turn.chunks.append(chunk)
            turn.transcribed += chunk

        for part in ((event.content.parts if event.content else None) or []):
            if part.inline_data and part.inline_data.data:
                turn.audio_bytes += len(part.inline_data.data)
            # A live model may also send the same sentence as text. Keep it
            # apart from the transcription so the two are never concatenated.
            if part.text and not event.partial:
                turn.written += part.text

        if event.turn_complete:
            return


def print_transcript(transcript: list[Turn]) -> None:
    for i, turn in enumerate(transcript, 1):
        print(f"\n[{i}] caller: {turn.said}")
        print(f"    tools : {turn.tools or '(none)'}")
        for call, args in zip(turn.tools, turn.tool_args):
            if call.startswith(("book_", "cancel_", "reschedule_")):
                print(f"      args: {args}")
        for answer in turn.tool_results:
            print(f"      -> {answer['tool']}: {answer['status']}  {answer['summary'][:110]}")
        print(f"    said  : {turn.spoken.strip()[:300] or '(nothing transcribed)'}")
        print(f"    audio : {turn.audio_bytes} bytes, {len(turn.chunks)} transcript chunk(s)"
              + ("  TIMED OUT" if turn.timed_out else ""))


if __name__ == "__main__":
    lines = sys.argv[1:] or [
        "Hi, do you have a court free tomorrow at ten in the morning?",
    ]
    print_transcript(asyncio.run(speak(lines)))
