# Padel CX — voice booking agent (Google ADK)

A customer-experience agent for a padel club. It books courts, private lessons
and group trainings, moves or cancels bookings, and answers club questions —
by voice or by text. Built on the **Google Agent Development Kit** with the
Gemini API (AI Studio key, free tier).

```
padel_cx/          the agent
  agent.py         root_agent + the spoken-conversation instruction
  tools.py         11 tools the model can call
  store.py         booking engine (availability, overlaps, prices, references)
  .env             your AI Studio key goes here (git-ignored)
data/club.json     courts, coaches, clinics, prices, FAQ — edit this freely
data/bookings.json written at runtime
tests/             27 checks over the whole booking flow, no API key needed
check_setup.py     verifies ADK, the key, and one real API call
```

## 1. Create the API key (you have to do this part — it needs your Google login)

1. Open <https://aistudio.google.com/apikey> and sign in.
2. **Create API key** → pick **Create API key in new project** (a fresh project
   keeps this key isolated from anything else you have).
3. Copy the key and paste it into `padel_cx/.env`:
   ```
   GOOGLE_GENAI_USE_VERTEXAI=FALSE
   GOOGLE_API_KEY=AQ....
   PADEL_MODEL=gemini-3.5-flash-lite
   PADEL_LIVE_MODEL=gemini-3.1-flash-live-preview
   ```
   Which models a key can reach varies - `check_setup.py` prints the list, and
   the two above are verified working on this key. The agent keeps its own
   `model` empty so ADK picks the text model for chat and the live model for
   voice; pinning one model for both breaks voice.

## 2. Keep billing off

A new AI Studio project has **no billing account attached**, which is exactly
what you want: the key then runs on the free tier and simply returns
`429 RESOURCE_EXHAUSTED` when you hit a limit instead of charging anything.
To confirm: in AI Studio the key's plan shows **Free**, and at
<https://console.cloud.google.com/billing/linkedaccount> the key's project
shows *This project has no billing account*. Do not click "Set up Billing" /
"Upgrade" in AI Studio — that is what turns on the paid tier.

Free tier covers both the text model and the live (voice) model, with daily
request caps and no data retention guarantees — fine for development.

## 3. Install and run

ADK is already installed in `.venv` (Python 3.12, `google-adk` 2.15.1).

```powershell
cd "C:\Users\FK Info\OneDrive\Documents\Padel_CX"
.\.venv\Scripts\python.exe check_setup.py        # checks the key + one API call
.\.venv\Scripts\adk.exe web .                    # dev UI at http://127.0.0.1:8000
```

In the dev UI pick **padel_cx**, then:

- type to chat, or
- click the **microphone** button to talk to it (and the camera button for video).
  Voice uses `gemini-3.1-flash-live-preview`: you speak, it speaks back, and it
  can be interrupted mid-sentence.

Terminal-only text chat: `.\.venv\Scripts\adk.exe run padel_cx`
HTTP API (no UI, for a phone/web front end): `.\.venv\Scripts\adk.exe api_server .`

## What it can do

| Tool | Purpose |
| --- | --- |
| `get_club_info` | hours, prices, rental, dress code, cancellation policy, parking, membership |
| `list_coaches` / `list_group_sessions` | coaches by level; clinics with next dates and free seats |
| `check_court_availability` | free courts for a slot, or the whole day; suggests nearby times when full |
| `book_court` | confirms a court, assigns the cheapest free one if none is chosen |
| `check_coach_availability` | a coach's free start times (coach **and** court must be free) |
| `book_private_training` | lesson + court in one booking, priced together |
| `book_group_session` | seats in a clinic, capacity-checked |
| `list_bookings` / `reschedule_booking` / `cancel_booking` | by name/phone or reference, with the 12-hour policy applied |

Guardrails that are code, not prompt: no double-booking a court or a coach, no
slots outside opening hours or in the past, only 60/90/120-minute bookings, no
lessons outside a coach's working days and hours, no level mismatch, no
overbooked clinics, no cancelling twice. The agent is told never to state a
price, slot or booking that did not come from a tool.

Conversation behaviour: short spoken turns, one question at a time, mirrors the
player's language (Arabic / French / English), always reads a booking back with
its price and waits for a clear yes before writing it, then gives the
reference once. Name and phone are remembered in session state after the first
booking.

## Tests

```powershell
.\.venv\Scripts\python.exe tests\test_booking_flow.py
```

Runs against a temporary copy of `club.json`, so your real `data/bookings.json`
is untouched. 27/27 passing.

## Making it your club

- `data/club.json` — name, address, hours, courts, prices, coaches, clinics, FAQ.
  The agent reads it per turn; no code change needed.
- `padel_cx/store.py` — replace `read_bookings` / `write_bookings` with calls to
  your real booking system (Playtomic, Matchi, your own API) and everything else
  keeps working.
- `padel_cx/agent.py` — tone, policy, and the `PADEL_MODEL` /
  `PADEL_LIVE_MODEL` env vars if you want to pin specific models.
- Telephony: `adk api_server` exposes a `/run_live` websocket; point a Twilio or
  LiveKit bridge at it to answer real phone calls.
