"""Drive a real live (voice) session and write down what happened.

The text evals talk to the agent through ``run_async``. Voice is a different
code path: a bidirectional socket, audio out, transcription back, and an
invocation lifecycle of its own - the whole call is one invocation. The
confirmation gate has to know whether the player has spoken since the
read-back, and that is not a question the text suite can answer, while the
whole no-booking-without-a-yes guarantee rests on it.

This driver opens one live session, speaks the caller's turns into it, and
returns a transcript: per turn, the tools the agent called and when, what it
said aloud (from the model's own output transcription), how much audio came
back, how long the caller sat in silence first, and how long the answer takes
to say. The last two matter because a single turn-duration number runs them
together, and only one of them is anyone waiting.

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
import time
import wave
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

#: What the live API wants coming *in*: 16 kHz 16-bit mono PCM.
INPUT_SAMPLE_RATE = 16_000
#: ~100 ms of it per message, which is what a phone bridge would send.
AUDIO_CHUNK_BYTES = INPUT_SAMPLE_RATE * 2 // 10

#: The live API answers in 24 kHz 16-bit mono PCM, so a byte count is a clock.
#: It is the only way to tell "the model was slow" from "the answer was long":
#: both show up as one slow turn, and only the first is a latency problem.
SPEECH_BYTES_PER_SECOND = 24_000 * 2


def pcm_of(fixture: Path) -> bytes:
    """The raw samples inside a caller fixture, checked for format first.

    A wrong sample rate does not fail loudly at the API - it is heard as a
    chipmunk or a drawl and comes back as nonsense transcription, which looks
    like the agent misunderstanding rather than the test misconfiguring.
    """
    with wave.open(str(fixture)) as w:
        shape = (w.getnchannels(), w.getframerate(), w.getsampwidth())
        if shape != (1, INPUT_SAMPLE_RATE, 2):
            raise ValueError(
                f"{fixture.name}: need mono {INPUT_SAMPLE_RATE} Hz 16-bit, got "
                f"{shape[0]} channel(s) at {shape[1]} Hz, {shape[2] * 8}-bit")
        return w.readframes(w.getnframes())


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
    #: True when this turn went down the line as audio rather than as text
    as_audio: bool = False
    #: what the model transcribed from the caller's audio - the ears, not the
    #: mouth. The whole booking rests on this being right.
    heard: str = ""
    #: what the model's own transcription says it spoke
    transcribed: str = ""
    #: every transcription piece as it arrived, for debugging the stream
    chunks: list[str] = field(default_factory=list)
    #: text parts, for a live model that answers in writing as well
    written: str = ""
    audio_bytes: int = 0
    timed_out: bool = False

    # --- what the caller experiences as waiting ---------------------------
    #: when the caller stopped speaking, i.e. when their turn went on the wire
    asked_at: float = 0.0
    #: when the first byte of audio came back - the length of the silence
    first_audio_at: float | None = None
    #: when the turn finished, which is when the caller may speak again
    done_at: float | None = None
    #: when each tool call arrived, relative to asked_at
    tool_at: list[float] = field(default_factory=list)

    @property
    def to_first_audio(self) -> float | None:
        """Seconds of silence before the caller heard anything.

        This, not the whole turn, is what a phone line feels. A turn that
        takes twelve seconds but starts talking after one is a normal
        conversation; a turn that says nothing for eight seconds sounds like
        a dropped call, whatever it does afterwards.
        """
        if self.first_audio_at is None:
            return None
        return self.first_audio_at - self.asked_at

    @property
    def total(self) -> float | None:
        """Seconds from the caller's question to the end of the answer."""
        if self.done_at is None:
            return None
        return self.done_at - self.asked_at

    @property
    def speech_seconds(self) -> float:
        """How long the answer takes to say out loud."""
        return self.audio_bytes / SPEECH_BYTES_PER_SECOND

    @property
    def spoken(self) -> str:
        """What the caller heard. The transcription is the record; text is a fallback."""
        return _said_once(self.transcribed or self.written).strip()

    @property
    def heard_clean(self) -> str:
        """What the caller's turn was understood as, de-duplicated."""
        return _said_once(self.heard)

    def spoke_about(self, *words: str) -> bool:
        """True when every word appears in what the agent said aloud."""
        heard = self.spoken.lower()
        return all(word.lower() in heard for word in words)


async def speak(turns: list[str | Path], model: str = "") -> list[Turn]:
    """Say each turn into one live session, in order, and report what came back.

    A turn is either a string, sent as text, or a path to a WAV fixture, sent
    as audio the way a phone bridge would send it. Audio turns are what prove
    the ears work: a phone number has to survive speech recognition before the
    booking can possibly be right.
    """
    if model:
        os.environ["PADEL_LIVE_MODEL"] = model
    from padel_cx.agent import root_agent  # imported after the env is set

    runner = InMemoryRunner(agent=root_agent, app_name="padel_cx_voice")
    session = await runner.session_service.create_session(
        app_name="padel_cx_voice", user_id="caller")
    queue = LiveRequestQueue()
    aloud = any(isinstance(turn, Path) for turn in turns)
    config = RunConfig(
        response_modalities=["AUDIO"],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        # With real audio the turn boundaries are marked explicitly rather than
        # left to voice activity detection. A fixture has no trailing silence
        # for a detector to find, and a test wants the same boundaries every
        # run rather than whatever the detector decides this time.
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True),
        ) if aloud else None,
    )

    transcript: list[Turn] = []
    stream = runner.run_live(user_id=session.user_id, session_id=session.id,
                             live_request_queue=queue, run_config=config)

    try:
        for line in turns:
            as_audio = isinstance(line, Path)
            turn = Turn(said=line.stem if as_audio else line, as_audio=as_audio)
            transcript.append(turn)
            turn.asked_at = time.perf_counter()
            if as_audio:
                queue.send_activity_start()
                pcm = pcm_of(line)
                for at in range(0, len(pcm), AUDIO_CHUNK_BYTES):
                    queue.send_realtime(types.Blob(
                        data=pcm[at:at + AUDIO_CHUNK_BYTES],
                        mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}"))
                queue.send_activity_end()
            else:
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
            turn.tool_at.append(time.perf_counter() - turn.asked_at)

        for answer in event.get_function_responses() or []:
            body = answer.response if isinstance(answer.response, dict) else {}
            turn.tool_results.append({"tool": answer.name,
                                      "status": body.get("status", "?"),
                                      "summary": str(body.get("summary", ""))[:200]})

        # Note the asymmetry: the RunConfig field is input_audio_transcription,
        # the event field is input_transcription.
        if event.input_transcription and event.input_transcription.text:
            turn.heard += event.input_transcription.text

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
                if turn.first_audio_at is None:
                    turn.first_audio_at = time.perf_counter()
                turn.audio_bytes += len(part.inline_data.data)
            # A live model may also send the same sentence as text. Keep it
            # apart from the transcription so the two are never concatenated.
            if part.text and not event.partial:
                turn.written += part.text

        if event.turn_complete:
            turn.done_at = time.perf_counter()
            return


def print_transcript(transcript: list[Turn]) -> None:
    for i, turn in enumerate(transcript, 1):
        how = "says aloud" if turn.as_audio else "types"
        print(f"\n[{i}] caller {how}: {turn.said}")
        if turn.as_audio:
            print(f"    heard : {turn.heard_clean or '(nothing transcribed)'}")
        print(f"    tools : {turn.tools or '(none)'}")
        for call, args in zip(turn.tools, turn.tool_args):
            if call.startswith(("book_", "cancel_", "reschedule_")):
                print(f"      args: {args}")
        for answer in turn.tool_results:
            print(f"      -> {answer['tool']}: {answer['status']}  {answer['summary'][:110]}")
        print(f"    said  : {turn.spoken.strip()[:300] or '(nothing transcribed)'}")
        print(f"    audio : {turn.audio_bytes} bytes, {len(turn.chunks)} transcript chunk(s)"
              + ("  TIMED OUT" if turn.timed_out else ""))
        silence = "never" if turn.to_first_audio is None else f"{turn.to_first_audio:.2f}s"
        whole = "-" if turn.total is None else f"{turn.total:.2f}s"
        tools = ", ".join(f"{name} at {at:.2f}s"
                          for name, at in zip(turn.tools, turn.tool_at)) or "no tools"
        print(f"    timing: {silence} silence, {turn.speech_seconds:.1f}s of speech, "
              f"whole turn {whole} ({tools})")


if __name__ == "__main__":
    lines = sys.argv[1:] or [
        "Hi, do you have a court free tomorrow at ten in the morning?",
    ]
    print_transcript(asyncio.run(speak(lines)))
