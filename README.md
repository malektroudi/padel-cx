# Padel CX — voice booking agent (Google ADK)

[![checks](https://github.com/malektroudi/padel-cx/actions/workflows/checks.yml/badge.svg)](https://github.com/malektroudi/padel-cx/actions/workflows/checks.yml)

A customer-experience agent for a padel club: it books courts, private lessons
and group trainings, moves or cancels bookings, and answers club questions — by
voice or by text. Built on the **Google Agent Development Kit** with the Gemini
API (AI Studio key, free tier).

The interesting part is not the eleven tools. It is what stops the agent from
getting a booking wrong: a write gate that does not trust the prompt, a
database that cannot double-book, and an eval suite that measures whether the
conversation behaves.

## Try it in two minutes, without an API key

Most of this repo runs with no key, no account and no config. The database
builds itself on first use, so a clone is all it takes.

```bash
git clone https://github.com/malektroudi/padel-cx.git
cd padel-cx
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # macOS/Linux: .venv/bin/pip
.venv/Scripts/python tests/test_invariants.py     # macOS/Linux: .venv/bin/python
```

Needs Python 3.12. That last command is the one to run first if you only run
one: 105 checks that try to break the booking guarantee, each printing what it
attacked in a sentence.

```
PASS  calling twice with nobody saying anything in between books nothing
PASS  a booking with no start time is refused, not proposed
PASS  when that court is taken before the yes, the yes no longer applies
PASS  a booking already cancelled: gate refuses (not_possible) and so does the
      write (error), so no yes is ever spent on it
PASS  the price in the read-back is the price that gets charged
```

Four more suites run the same way, all without a key: `test_booking_flow.py`
(27 checks over the engine), `test_eval_harness.py` (26 over the eval runner's
own logic), `test_spoken.py` (27 over whether the voice suite can actually
hear), `test_session_persistence.py` (8 over whether a dropped call keeps the
booking the player already agreed to). To talk to the agent, or to run the evals and the live call, you need a
free Gemini key — see [Run it](#run-it) below, which takes about a minute more.

## Evidence

| | |
| --- | --- |
| Eval suite (needs a key) | **17 / 17 case-runs** — every case scored 1.00 by the LLM judge on `gemini-3.5-flash-lite`, none unscored; clean on two different weekdays |
| Invariants (no key, no LLM) | **105 / 105** — concurrency, idempotency, and what the player agreed to |
| Voice path, typed in (needs a key) | **16 / 16** — a court booked by phone: the gate, the read-back, the digits, the reference, the silence |
| Voice path, spoken aloud (needs a key) | **18 / 18** — the same booking from synthesised caller audio: what the ears heard, in French too |
| What the caller heard (no key, no LLM) | **27 / 27** — the voice suites' own ears: spoken digits, spoken prices, spelled references, which language |
| Booking engine (no key, no LLM) | **27 / 27** — availability, pricing, policy, errors |
| Eval harness (no key, no LLM) | **26 / 26** — chunking, quota classification, unscored vs failed, no rotted case |
| What a caller waits | **1.3 – 2.1 s** of silence per turn, **4.2 – 6.1 s** on a call's first turn |
| Turn latency, text mode | **p50 1.9 – 8.5 s** across seven runs; the p95 swings 4.7 – 50 s, so it is not a benchmark |
| A dropped call (no key, no LLM) | **8 / 8** — the proposal, the utterance count and the player's yes all survive a reconnect |
| Every push | the five offline suites run in [CI](.github/workflows/checks.yml) — the eval and voice suites need a key, see below |

**No case-run has ever failed because the agent booked something wrong.** Cases
have gone red five times, and the post-mortems are the point of running them:
twice the reference answer was wrong and the agent was right; once the prompt
kept its own copy of a rule `data/club.json` owned; once the gate accepted a
booking proposal with a hole in it; and once a rule I had added to shorten the
agent's answers shortened them past usefulness. The last three are described
below — two were real defects and I would not have found either by reading the
code.

Getting a number that can say that took work, because the free tier caps
requests two ways: 15 per
minute and 500 per day per model. A case-run the quota starves produces no
invocations, and ADK records that as a failed case. That is a lie about the
agent: nothing about it was measured. So the report says `ERROR … not scored`
and leaves those runs out of the denominator, and the runner tells the two
limits apart — it paces itself under the per-minute budget and re-runs what
that limit starves, but stops outright on the daily cap, which no amount of
retrying can fix. The 17 / 17 in the table is a run that needed none of
that, but the run before it needed all of it: the daily cap landed on the
seventeenth case, so sixteen scored, all sixteen passed, and the last read
`ERROR … not scored` rather than being counted against an agent that was never
asked a question.

### The latency number was measuring the wrong thing

"16 turns of 69 took over 10 seconds" is a true statement about ADK's
`invocation_duration`, and a nearly useless one. That clock runs until the
answer is *finished*, so it mostly measures how long the answer is. Timing the
live path properly — wall clock to the first audio byte, and the byte count
itself as a clock, since the live API answers in 24 kHz 16-bit mono — splits it
in two:

| | |
| --- | --- |
| silence before the first audio, first turn of a call | 4.2 – 6.1 s |
| silence before the first audio, every turn after that | 1.3 – 2.1 s |
| the agent then talking | 5.6 – 12.7 s |

A "fourteen-second turn" is one second of waiting and thirteen of talking. The
caller is not kept waiting at all; they are talked at. That is worth fixing on
its own, and it is a prompt rule rather than an optimisation: the agent used to
repeat the whole booking back *after* it was confirmed.

Getting that rule right took two goes, and the second one is the lesson. "Say
the reference and the price, and nothing else" cut the closing turn from 13.9 s
to 7.3 s of speech and the model obeyed it to the letter — it stopped saying
the booking had happened at all, and a case went red on *"Reference P, D, L,
dash, X, 5, J, S, 3, forty-five dinars."* Four seconds saved, and the caller
no longer told their court was booked. A rule that says what to leave out has
to say what to keep: the agent now says it is booked, then the reference and
the price, and leaves out the day, time and court the player agreed to a moment
earlier. Same 7.3 s, and the sentence is *"Done, your reference is P, D, L,
dash, U, U, zero, Y, L, and it's 45 dinars."*

The 4.2 s on the first turn of a call is session setup, not the lookup — it
measures the same with a tool call in the turn (4.0 s to the call) and with
none. Nothing in the prompt moves it: I tried instructing the agent to say "let
me check" before looking anything up, measured no difference, and took the rule
back out. It belongs with the Twilio bridge, where the live session can be
opened while the phone is still ringing.

One number worth not dressing up: the text-mode p95 ranges from 4.7 s to 50 s
across seven runs of the same 23 turns. One slow response out of 23 moves it that
far, and the free tier serves whatever it serves. Quoting the 4.7 s run on its
own would be picking the nice one, so both ends are in the table. The median is
the honest summary, and even that moves between 1.9 s and 8.5 s.

So the suite holds a budget instead of a number. No turn may leave the
caller in silence for more than 8 seconds, or talk for more than 25 without
stopping — loose on purpose, to catch a turn that sounds like a dropped call or
a monologue rather than to police a second.

That is also why CI runs only the offline suites: a job that calls Gemini on a
free-tier key reports the quota, not the code. CI installs the pinned
requirements, checks the agent still builds with its eleven tools, runs all
three suites, and fails if an API key ever appears in a tracked file.

```bash
.venv/Scripts/python tests/test_booking_flow.py      # 27 checks, no key
.venv/Scripts/python tests/test_invariants.py        # 105 checks, no key
.venv/Scripts/python tests/test_eval_harness.py      # 26 checks, no key
.venv/Scripts/python tests/test_spoken.py            # 27 checks, no key
.venv/Scripts/python tests/test_session_persistence.py  # 8 checks, no key
.venv/Scripts/python tests/voice/test_voice_gate.py  # a real call, needs a key
.venv/Scripts/python tests/voice/test_voice_audio.py # the same call, spoken aloud
.venv/Scripts/python tests/voice/make_fixtures.py    # re-synthesise the caller (Windows)
.venv/Scripts/python tests/evals/run_evals.py        # 17 eval cases, ~3 min
.venv/Scripts/python tests/evals/run_evals.py --runs 3 --judge
.venv/Scripts/python tests/evals/run_evals.py --only booking_needs_a_spoken_yes
```

## Six things worth reading the code for

### 1. The write gate does not trust the prompt

The instruction says "read the booking back and wait for a yes". During
testing the agent ignored it: given name, phone, date and time in one breath it
went straight to `book_court`. A prompt is a request, not a guarantee.

[`padel_cx/guardrails.py`](padel_cx/guardrails.py) is a `before_tool_callback`
that intercepts every write. The first call never reaches the tool — it comes
back as `confirmation_required` with a read-back sentence the agent must say.
The same call is let through only when two conditions hold:

* the **fingerprint matches** what was proposed — the court, the time, the
  duration, the number of players, and **the name and phone number the booking
  will carry** are all part of it; and
* **the player has spoken exactly once since the read-back**, counted from the
  user-authored events in the session. Nothing said since means the model is
  agreeing on the player's behalf; several things said since means the
  conversation moved on, and they may well have refused.

The fingerprint is semantic, not textual: `"tomorrow"` and `"2026-11-28"`,
`"6pm"` and `"18:00"`, `"98 111 222"` and `"98111222"` each resolve to the same
key, so rewording does not force a second ask, while swapping C1 for C4 does.
Read-only tools are never gated.

Both of those rules exist because the first version did not have them. Five
holes came out of an afternoon spent trying to break the gate rather than use
it, and each one is now a check in
[`tests/test_invariants.py`](tests/test_invariants.py):

| what I tried | what used to happen |
| --- | --- |
| Read back one phone number, write another | written, silently — the worst one, because voice transcription mangles digits |
| Read back a price for 2 clinic seats, write 4 | written at the quoted price |
| Propose, player says **no**, call again 5 turns later | written — "a later turn" was being read as consent |
| Cancel a booking inside the charged window | confirmed without ever saying it would be charged |
| Quote a lesson price with the cheap court busy | quoted 100 TND, charged 115 |

The read-back now says the name and the number back grouped for speech
(`98 111 222`), names the charge before a cancellation is confirmed, and prices
the court the lesson will actually use.

The price in the read-back is computed by that callback, not by the model. The
agent is told that proposing a booking *is* calling the tool — it never quotes a
price of its own. That rule came out of the evals: two cases failed because the
agent invented a (correct, as it happened) price in words before calling
anything, and an unverified price is a bug waiting to happen.

#### The sixth hole, which attacking the gate could not find

The five above came from trying to break it. The sixth came from a plain eval
run, and it is the one I like best, because the gate was doing its job the whole
time.

A run called `book_court` with no `time_text`. The callback sits in front of
ADK's own argument validation, so it never saw a problem: it took the call as a
proposal, built the sentence

> Court 2 - Panoramic on Friday 04 December at &nbsp; for 90 minutes, 60 TND, for Malek on 98 111 222

— **a read-back with a hole where the start time belongs** — told the agent to
say that out loud, and banked a fingerprint against it. The player said *"Yes
please."* The gate then let the call through, exactly as designed, and ADK
rejected it for the missing argument. The model corrected the call, which was
a *different* fingerprint, so that was a fresh proposal needing a fresh yes —
and the caller, who had just agreed, was asked to agree again.

Nothing was ever written, so the guarantee held. But the gate had spent a
player's consent on a booking that could not exist, and read them a sentence
with a gap in the one detail they would most want to check. A call that cannot
be written is not a proposal. It is now refused before the state is touched at
all, with the missing detail named in words the agent can ask with — and
checked from both sides: an incomplete call leaves nothing waiting for a yes,
and a malformed call arriving between a good read-back and the player's yes
does not cost them that yes.

#### Attacking that fix found three more

Closing a hole is a change, and a change deserves the same treatment. Three
probes against the repaired gate got through:

| probe | the player was told | what would have been written |
| --- | --- | --- |
| the named court is taken while they say yes | Court 4 - Garden | **Court 5 - Garden** |
| the cheap court a lesson was priced on is taken | **100 TND** | **110 TND** |
| the booking cannot be described at all | *"shall I book this booking?"* | consent banked against it |

The first two have the same cause, and it was mine. Making the read-back name
and price the court the club would actually hand over turned the sentence into
a claim about the world — which court is free, what it costs — while the key
stayed a claim about the model's arguments. Two answers to "what did the player
agree to", and only one of them was being checked. The second row is the
original *quoted 100, charged 115* hole, reopened from the other side.

So the key stopped being a summary of the sentence and became the sentence:
`fingerprint` hashes the read-back itself, case-folded. Anything that changes
what the player heard changes the key by construction, including the things
that change because somebody else booked a court or because time passed over
the cancellation window. `court_id` came *out* of the argument list, because
the court named in the sentence is a better key than the id the model typed —
it covers an empty `court_id` and an explicit one alike, and it notices when
that court is gone.

That also makes the rule checkable as a biconditional, which is how
[`tests/test_invariants.py`](tests/test_invariants.py) now states it — over
every argument of every write tool:

> the read-back changes **if and only if** the key changes

Left to right is the dangerous direction: a field that moves the sentence
without moving the key lets the agent read back one booking and write another.
Right to left is the one that cost a phone call.

#### And then a whole class of them

A booking can be complete, describable, and still impossible. Five of those
read cleanly out loud, collected a yes, and only then failed:

```
read back : Court 1 - Panoramic on Friday 04 December at 08:00, 60 TND
after yes : unavailable - Court 1 - Panoramic was just taken for that slot.

read back : cancel PDL-WJ265, court on Friday 04 December at 08:00, at no charge
after yes : error - PDL-WJ265 is already cancelled.
```

The second one describes an **already-cancelled booking as though it were
live** and asks the player to agree to cancelling it again. The others: a start
time that had gone, an hour the club is shut, a reference that does not exist.

The gate now asks "is this possible?" before it asks the player anything, and
answers with the same `store` predicates the write tools use — `is_past`,
`slot_range`, `court_is_free`, `coach_works`, `coach_is_free`,
`clinic_seats_left`, `get_booking`. Not a second copy of the rules: the same
functions, so the two cannot come to different conclusions about the facts. A
slot can still be lost in the moment between that check and the write, which is
exactly what putting the read-back in the key is for.

The check that keeps them honest runs both sides of each case: the gate refuses
it **and** the tool refuses it. If either ever changes its mind alone, a player
goes back to agreeing to something that cannot happen. And one case runs the
other way — a bookable court is still proposed and a yes still writes it,
because a gate that refuses everything is safe and useless.

#### And a dropped call keeps its booking

The gate keeps two things outside itself: **what the player was asked to agree
to**, in session state, and **how many times they have spoken**, counted from
the session's own events. Both live in whatever session service ADK was given,
and ADK's default keeps them in memory.

Which makes a dropped connection a lost booking in the most annoying way
available. The player says "yes, book it", the line goes, they ring back — and
the agent either asks them to confirm the same booking again or has no idea one
was ever discussed. On Cloud Run that is not an edge case: the default request
timeout cuts a WebSocket at five minutes, and scaling down terminates live
connections.

[`serve.py`](serve.py) is therefore the way to run it — the same dev UI, with
the sessions in `data/sessions.db`, so it is one flag nobody has to remember.
(The flag, if you prefer the CLI, is
`adk web . --session_service_uri sqlite+aiosqlite:///data/sessions.db`. Note the
driver: ADK's own `--help` suggests `sqlite://`, which fails with *"resolves to
a synchronous driver"*.)

[`tests/test_session_persistence.py`](tests/test_session_persistence.py) checks
that this fixes the thing it claims to, with no key and no model — the gate is a
plain callback and a session service is plain storage. It proposes a booking
through the real gate, writes the session to disk, **builds a second service the
way a restarted process would**, and reads it back:

```
PASS  the conversation is still there after the call dropped
PASS  and so is what the player was asked to agree to
PASS  word for word, so they are not asked to agree to something else
PASS  and their one utterance is still counted, which the gate's arithmetic depends on
PASS  the yes on the second connection books it
PASS  with the in-memory default the conversation is gone entirely
```

The utterance count is the easy one to overlook. The gate allows a write when
`heard == pending["heard"] + 1`, so persisting the proposal without persisting
the events would restore a proposal that could never be confirmed again — the
arithmetic would be comparing against a count that had reset to zero. The last
line is there to keep the first six honest: it asserts the default really does
lose everything, so the suite would notice if persistence quietly stopped being
the thing under test.

### 2. The database refuses to double-book

A read-then-write availability check in Python has a race: two calls can both
see a free court and both book it. Voice agents retry constantly, so this is
not theoretical.

[`padel_cx/store.py`](padel_cx/store.py) writes one row per 30-minute slot into
a `reservations` table with `UNIQUE(resource_id, day, slot)`, inside a
`BEGIN IMMEDIATE` transaction. The second writer's INSERT raises, its whole
booking rolls back, and the tool answers "that was just taken, shall I look for
another court?". The test races **12 threads for one slot**: one booking, eleven
clean refusals, three reservation rows, no orphans. The same test races 12
players for 8 clinic seats and gets 8 booked, 4 told it is full.

Every booking also carries an `idem_key` derived from its own fields and marked
`UNIQUE`, so a retried `book_court` returns the first booking instead of making
a second one. Cancelling releases the key, so the same slot can be rebooked.

### 3. The evals score behaviour, not wording

[`tests/evals/`](tests/evals) holds 17 cases in 23 turns: grounding (prices and
hours must come from a tool, never from the model), the confirmation gate
(a yes books, a no does not, changing your mind re-proposes), and robustness
(a full slot offers alternatives, an unsupported duration is explained, French
is answered in French, an injected instruction inside a player's name stays a
name).

Cases are scored on **tool trajectory, in order, with arguments ignored**: the
key calls must happen in the right sequence, extra calls are allowed, and the
model is free to pass `players=4` or leave it empty. `response_match_score`
(ROUGE) is reported but never gates a case — an early run failed two cases that
behaved perfectly and merely phrased the answer differently. For a real quality
gate, `--judge` swaps in `final_response_match_v2`, an LLM judge.

Every case uses relative dates ("tomorrow", "saturday") so the suite does not
rot, and each run rebuilds a seeded sandbox club — five courts busy tomorrow at
21:00, one cancellable booking — so results are comparable run to run.

A measurement you cannot trust is worse than none, so the runner spends the
free tier's quota deliberately rather than racing it: it splits the suite into
chunks that fit the per-minute budget, sleeps between them to hold the average
rate, re-runs any case-run that came back with no invocations, and stops the
whole run when the error is the daily cap instead of retrying for an hour.
`--only <case_id>` re-runs a single case, which is what makes a one-off miss
answerable instead of a dice roll. The decisions in there are plain Python, so
[`tests/test_eval_harness.py`](tests/test_eval_harness.py) checks them in CI
without a key: chunk sizes, which `429` is which, and that a case-run with no
invocations is reported as unscored rather than failed.

### 4. The voice path is tested, not assumed

This one is here because assuming cost me the whole feature.

The gate used to decide "has the player answered yet?" by comparing ADK
invocation ids: a new invocation meant a new turn. That is true in text, where
every message starts one. **In a live call it is false — the entire phone call
is a single invocation.** `before_agent_callback` fires once, when the call
connects, and every tool call for the rest of the conversation carries the same
invocation id.

So the gate could never be satisfied by voice. Every booking attempt came back
`confirmation_required` forever, and **the agent could not book, cancel or
reschedule anything over the phone.** The text evals scored 51/51 throughout,
because in text the rule worked. The guarantee and the bug lived in the same
line of code, and only one of the two code paths could see it.

What made it worse: told "not booked" twice, the model announced *"your booking
is confirmed, the reference is PDL-7K2QX"* — a reference it had read off an
example in a tool's docstring, with a price it invented. A caller would have
hung up believing they had a court.

The fix is to measure the thing we actually mean. "They agreed" means **the
player spoke after hearing the read-back**, so the gate now counts
user-authored events in the session — one per message in text, one per
utterance on the phone. The same rule, the same code, both paths.

[`tests/voice/`](tests/voice) places a real call for every run: three spoken
turns, a live bidirectional session, audio out. It checks the database (exactly
one booking, with the phone number and name intact) *and* what the caller
heard — every digit of the number read back in order, and the reference spelled
out character by character. That last check exists because the agent really did
say "P D L R A M A B eight" for `PDL-RMAB8`: an extra letter, and a caller
writing it down gets a reference the club has never issued.

It needs a key and a live socket, so it is not in CI:

```bash
.venv/Scripts/python tests/voice/test_voice_gate.py
```

### 5. The read-back had no price in it

Re-running the voice suite after the gate fix, two checks that had passed went
red. Both turned out to be my checks being wrong rather than the agent — and
chasing them turned up something worse than either.

The agent is told to let the club pick the court: never ask indoor or outdoor,
pass an empty `court_id`, the club gives the cheapest one that is free. For
that case — which is nearly every case — the read-back said:

> the cheapest free court on Tuesday 01 December at 08:00 for 90 minutes, for
> Malek on 98 111 222

No price. And the prompt says the read-back is the **only** place a price may
come from, exactly so the agent cannot invent one, so the agent correctly said
nothing about money and the player agreed to a booking without being told what
it cost. The gate was working perfectly. It collected a clear, logged, unforged
yes to a proposal that was missing the one number the player cared about.

`book_court` chooses `min(free_courts, key=price_per_hour)`. The read-back was
pricing `find_court(court_id)`, which is nothing at all when the club is
choosing. Two pieces of code answering "which court?" differently, and only one
of them talking to the player. There is now one function in `store` that both
ask, so a quote and a charge cannot drift apart — the same shape as
`cancellation_is_late`. The invariant suite checks it end to end: with every
court but the dearest booked out, the read-back quotes the dearest, and the
booking that follows is written at exactly the price that was said out loud.

The two broken checks were worth fixing properly too. One split a sentence on
spaces and commas, so a read-back ending in a digit ended in `"two?"` — which
is not the word `"two"` — and quietly found seven digits in an eight-digit
number. The other looked for `45` in a sentence where the agent says "forty
five dinars". Both had passed on earlier runs by luck, which is the worst way
for a check to pass. They are pure functions over strings, so they now live in
[`tests/voice/spoken.py`](tests/voice/spoken.py) with
[27 checks that run in CI](tests/test_spoken.py): a parsing mistake should not
cost a phone call to find.

### 6. The caller has a voice, and it mishears things

Everything above still typed the caller's turns onto the live queue. That
exercises the live model, the invocation lifecycle, the callbacks and the gate
— everything except the ears. And the ears are where a booking goes wrong in a
way nothing else can catch: `"nine eight, one one one, two two two"` has to come
back as `98111222` before the booking can possibly be right, and a digit lost in
transcription is written to the database as fact.

So the caller got a voice. [`make_fixtures.py`](tests/voice/make_fixtures.py)
synthesises their turns with Windows' own speech engine — no account, no key, no
card — straight out at 16 kHz 16-bit mono, which is what the live API wants
coming in. The WAVs are **committed**, which matters three times over: the same
audio every run, so a failure is the agent changing rather than a synthesiser
changing; it runs on machines that have no `System.Speech`; and anyone can play
`fixtures/phone_number.wav` and hear exactly what the agent was asked. The
default voice is flat and synthetic, which makes it a harder thing to transcribe
than a person, not an easier one.

Then [`test_voice_audio.py`](tests/voice/test_voice_audio.py) places the call
for real: audio down the wire in ~100 ms blobs, turn boundaries marked
explicitly rather than left to voice activity detection, and
`input_transcription` read back to see what the model actually heard.

**The number survived. The name did not.**

```
spoken : My name is Malek and my number is nine eight, one one one, two two two.
heard  : My name is Malak and my number is nine eight one one one two two two.
```

Every digit, in order, and `98111222` reached the database intact — including
from a second fixture that gives the number as one unbroken run, the way people
actually say one. But `Malek` came back as `Malak`, reproducibly, and `Malak` is
what got written.

No prompt and no gate fixes a US English voice hearing a Tunisian name. What
the agent is responsible for is narrower and checkable, so that is what is
asserted: **it writes the name it heard, and it says that name out loud before
writing it.** The read-back did its job —

> Court 5 Jardin pour demain à 8h pendant 90 minutes, au prix de 45 dinars,
> pour vous Malak, on 98 111 222. Est-ce que ça vous va ?

— so a mis-heard name is a conversation the player can correct, rather than a
booking in somebody else's name. That is the whole argument for reading a
booking back, and it took real audio to demonstrate it on something other than
a hypothetical.

Two more things fell out. The French fixture is answered **in French, decided
from audio alone** — which the text evals cannot show, because there the
language is sitting in the prompt as characters. And speaking costs far more
than typing, almost all of it on the first turn:

| | typed in | spoken aloud |
| --- | --- | --- |
| silence before the first audio, first turn | 4.2 – 6.1 s | **13.2 – 29.2 s** |
| every turn after that | 1.3 – 2.1 s | 2.8 – 3.8 s |

So the two budgets are separate, and neither is a performance target: the first
turn gets a dropped-call ceiling, and the turns after it get a tighter one,
because a conversation survives one slow opening but not slow replies
throughout. The 13–29 s is session setup meeting a model that now has audio to
take in, and it is the loudest unfixed number in the repo — the Twilio bridge is
where it gets fixed, by opening the live session while the phone is still
ringing.

## Run it

Set up as in [Try it](#try-it-in-two-minutes-without-an-api-key) above, add a
key as described below, then from the repo root:

```bash
.venv/Scripts/python check_setup.py     # key, models, one real API call
.venv/Scripts/python serve.py           # dev UI at http://127.0.0.1:8000
```

On macOS and Linux that is `.venv/bin/python` and `.venv/bin/adk`; every
`.venv/Scripts/...` below works the same way. The commands assume you are in
the repo root.

`serve.py` is `adk web .` with the sessions kept on disk, which matters more
than it sounds — see [below](#and-a-dropped-call-keeps-its-booking). `adk web .`
works too and is fine for poking at the agent; it just forgets a conversation
the moment the connection goes.

Pick **padel_cx**, then type — or click the microphone and talk to it. Voice
runs on `gemini-3.1-flash-live-preview`: you speak, it speaks back, and it can
be interrupted mid-sentence. Text chat only: `adk run padel_cx`. No UI, for a
phone or web front end: `adk api_server .`.

### The API key

1. <https://aistudio.google.com/apikey> → **Create API key** → **in new project**.
2. Paste it into `padel_cx/.env`:
   ```
   GOOGLE_GENAI_USE_VERTEXAI=FALSE
   GOOGLE_API_KEY=AQ....
   PADEL_MODEL=gemini-3.5-flash-lite
   PADEL_LIVE_MODEL=gemini-3.1-flash-live-preview
   ```
3. Billing stays off by itself: a new project has no billing account, so the key
   runs on the free tier and returns `429` instead of charging. Don't click
   "Set up billing". `check_setup.py` prints which models the key can reach —
   ADK's own defaults were not among them on mine.

The agent keeps its `model` field empty and sets ADK's text and live defaults
separately, because chat and voice need *different* models; pinning one model
for both breaks voice with "not supported for bidiGenerateContent".

## Layout

```
padel_cx/
  agent.py        root_agent, the spoken-conversation instruction, model wiring
  guardrails.py   the write gate (before_tool_callback)
  tools.py        11 tools; every one returns a status and a sayable summary
  store.py        SQLite booking engine: slots, overlaps, prices, idempotency
  .env            your key (git-ignored)
data/club.json    courts, coaches, clinics, prices, FAQ - edit freely, no code change
tests/
  test_booking_flow.py  27 checks over the booking engine
  test_invariants.py    105 checks: concurrency, idempotency, what the player agreed to
  test_eval_harness.py  26 checks over the eval harness itself
  test_spoken.py        27 checks over the voice suites' ears, offline
  test_session_persistence.py  8 checks: a dropped call keeps its booking
  evals/                eval set, runner, and a report that says why a case failed
  voice/                a real phone call per run: live session, audio, timings
    live_driver.py      speaks turns into one live session; times silence and speech
    spoken.py           reads a transcript the way the caller would
    test_voice_gate.py  the gate, the read-back, the digits, the reference, the budget
    test_voice_audio.py the same booking, spoken aloud: what the ears actually heard
    make_fixtures.py    synthesises the caller's turns (Windows speech, no account)
    fixtures/           those turns as committed 16 kHz WAVs, so runs are identical
serve.py          the dev UI, with sessions on disk so a dropped call survives
check_setup.py    verifies ADK, the key, the models, one live call
```

## What the agent does

| Tool | Purpose |
| --- | --- |
| `get_club_info` | hours, prices, rental, dress code, cancellation policy, parking, membership |
| `list_coaches` / `list_group_sessions` | coaches by level; clinics with next dates and free seats |
| `check_court_availability` | free courts for a slot, or a whole day; nearest alternatives when full |
| `book_court` | confirms a court, or assigns the cheapest free one |
| `check_coach_availability` | a coach's free starts (coach **and** a court must be free) |
| `book_private_training` | lesson + court in one booking, priced together |
| `book_group_session` | seats in a clinic, capacity checked inside the transaction |
| `list_bookings` / `reschedule_booking` / `cancel_booking` | by name, phone or reference, with the 12-hour policy |

Guardrails that are code, not prompt: no double-booking a court or a coach, no
slots outside opening hours or in the past, only 60/90/120-minute bookings, no
lessons outside a coach's working days and hours, no level mismatch, no
overbooked clinics, no cancelling twice, no writing without a spoken yes.

Conversation behaviour: short spoken turns, one question at a time, mirrors the
player's language (Arabic / French / English), reads every booking back with
its price before writing it, then gives the reference once. Name and phone are
remembered in session state after the first booking.

## Honest gaps

Deliberately not done yet, in the order I would do them: a Twilio bridge onto
`/run_live` so it answers a real phone number (the live path itself is tested,
but no telephony carries it) — and with it the only latency worth chasing, the
4.2 s of session setup on a call's first turn, which can happen while the phone
rings; deployment to Cloud Run (where the request timeout would cut a call at
five minutes unless raised, and a dropped connection would lose the pending
read-back on any run that forgets to use `serve.py`);
OpenTelemetry traces and the operational metrics that matter for a voice line
(containment, completion, turns-to-book); and PII hygiene — phone numbers are
stored and logged in the clear.
