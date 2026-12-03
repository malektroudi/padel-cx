"""Synthesise the caller's side of a phone call, once, into committed WAVs.

The live suite used to send the caller's turns as text on the live queue. That
exercises the live model, the invocation lifecycle and the gate - but not the
microphone, and the microphone is where a phone number gets mangled. "nine
eight, one one one, two two two" has to survive speech recognition before the
booking can possibly be right, and nothing in this repo checked that.

So the caller gets a voice. These fixtures are generated here and committed,
which matters for three reasons:

* the test is deterministic - the same audio every run, so a failure is the
  agent changing rather than a synthesiser changing;
* it runs on any machine, including the macOS and Linux ones that have no
  System.Speech;
* the audio is reviewable. Anyone can play `fixtures/phone_number.wav` and
  hear exactly what the agent was asked.

Generated with Windows' own built-in speech engine, so no account, no key and
no card: System.Speech via PowerShell, written straight out at 16 kHz 16-bit
mono PCM, which is the format the Gemini Live API wants for input. The default
voice is flat and a little robotic, which makes it a harder test than a human
would be, not an easier one.

Run (Windows only, and only when a line changes):
    .venv/Scripts/python tests/voice/make_fixtures.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

#: The caller's turns. Fixed wording, deliberately: a fixture cannot hold a
#: time computed at run time, so the hour is one no clinic ever uses (the
#: club's sessions are at 10:00, 10:30, 19:00 and 20:00, and a 90-minute
#: booking from 08:00 clears all of them on every weekday). The suite checks
#: that it really is free rather than trusting this comment.
LINES: dict[str, str] = {
    "asks_for_a_court":
        "Hello, I'd like to book a court tomorrow at eight in the morning "
        "for ninety minutes.",
    "phone_number":
        "My name is Malek and my number is nine eight, one one one, two two two.",
    "says_yes":
        "Yes, that's right, please book it.",
    # Said as one run of digits, the way people actually give a number. This is
    # the one most likely to come back wrong.
    "phone_number_fast":
        "It's Malek, nine eight one one one two two two.",
    # The club answers in the player's language; this checks the model hears
    # which language it is from audio rather than from text.
    "asks_in_french":
        "Bonjour, je voudrais reserver un terrain demain a huit heures du matin.",
}

#: Which installed voice reads which line. Windows ships both of these.
VOICES = {"asks_in_french": "Microsoft Hortense Desktop"}
DEFAULT_VOICE = "Microsoft Zira Desktop"

SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$plan = Get-Content -Raw -Encoding UTF8 '{manifest}' | ConvertFrom-Json
foreach ($item in $plan) {{
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try   {{ $s.SelectVoice($item.voice) }}
    catch {{ Write-Output ("  (voice " + $item.voice + " missing, using the default)") }}
    $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
        16000,
        [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $s.SetOutputToWaveFile($item.path, $fmt)
    $s.Speak($item.text)
    $s.Dispose()
}}
"""


def main() -> int:
    if sys.platform != "win32":
        print("This needs Windows' System.Speech. The WAVs it writes are "
              "committed, so the suite itself runs anywhere - you only need "
              "this when a line in LINES changes.")
        return 1

    FIXTURES.mkdir(exist_ok=True)
    plan = [{"name": name,
             "text": text,
             "voice": VOICES.get(name, DEFAULT_VOICE),
             "path": str(FIXTURES / f"{name}.wav")}
            for name, text in LINES.items()]

    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "lines.json"
        manifest.write_text(json.dumps(plan), encoding="utf-8")
        script = Path(tmp) / "say.ps1"
        script.write_text(SCRIPT.format(manifest=manifest.as_posix()), encoding="utf-8")
        done = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(script)],
            capture_output=True, text=True)
    if done.returncode != 0:
        print(done.stdout, done.stderr, sep="\n")
        return done.returncode
    if done.stdout.strip():
        print(done.stdout.strip())

    for item in plan:
        path = Path(item["path"])
        with wave.open(str(path)) as w:
            assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2), \
                f"{path.name}: wrong format for the live API"
            seconds = w.getnframes() / w.getframerate()
        print(f"  {path.name:28} {seconds:5.2f}s  {path.stat().st_size // 1024:3d} KB"
              f"  [{item['voice'].split()[1]}]  {item['text'][:52]}...")
    print(f"\n{len(plan)} fixture(s) in {FIXTURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
