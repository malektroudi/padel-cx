"""Run the eval suite against a freshly seeded sandbox club.

Every run starts from the same world, so results are comparable:
  * all five courts are busy tomorrow at 21:00 (the "offer alternatives" case)
  * PDL-EVAL1 exists and is cancellable (the cancellation case)

The AI Studio free tier caps requests two ways: 15 per minute, and 500 per day
per model. Pacing answers the first; nothing answers the second, so a run that
meets it stops instead of retrying. A whole run is 23 turns
(46 with --judge, which adds a judge call per turn), so an unpaced run spends
itself on 429 backoff and any case whose retries expire inside the one-minute
window dies with no invocations recorded - scoring nothing and looking like a
behaviour failure. So this runner spends the quota deliberately: it splits the
suite into chunks small enough to fit the budget, sleeps between them to hold
the average rate, and re-runs anything that still came back unscored. What the
report prints is then the agent's behaviour, not the state of the quota.

Usage:
    .venv/Scripts/python.exe tests/evals/run_evals.py             # one run
    .venv/Scripts/python.exe tests/evals/run_evals.py --runs 3    # variance
    .venv/Scripts/python.exe tests/evals/run_evals.py --only booking_needs_a_spoken_yes
    .venv/Scripts/python.exe tests/evals/run_evals.py --rpm 0     # no pacing
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SANDBOX = HERE / ".sandbox"
EVALSET = HERE / "booking.evalset.json"
HISTORY = ROOT / "padel_cx" / ".adk" / "eval_history"
MANIFEST = HERE / ".last_run.json"
WORK = HERE / ".chunks"

# One model call per turn, plus one judge call per turn when --judge is on.
CALLS_PER_TURN_JUDGE = 2
# Leave the quota some headroom: ADK's own retries also spend requests.
BUDGET_SAFETY = 0.8


def seed() -> None:
    """Rebuild the sandbox club and its bookings from scratch."""
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX, ignore_errors=True)
    SANDBOX.mkdir(parents=True)
    shutil.copy(ROOT / "data" / "club.json", SANDBOX / "club.json")

    os.environ["PADEL_DATA_DIR"] = str(SANDBOX)
    sys.path.insert(0, str(ROOT))
    from padel_cx import store  # imported after PADEL_DATA_DIR is set

    tomorrow = store.parse_date("tomorrow")
    conn = store.connect()
    with conn:
        for i, court in enumerate(store.courts()):
            reference = f"PDL-SEED{i}"
            conn.execute(
                """INSERT INTO bookings (reference, idem_key, kind, status, date, start_time,
                       duration_minutes, court_id, coach_id, clinic_id, player_name, phone,
                       players, level, price, created_at)
                   VALUES (?, ?, 'court', 'confirmed', ?, '21:00', 90, ?, NULL, NULL,
                           'Seed', '00000000', 4, NULL, 60.0, '2026-01-01T00:00:00')""",
                (reference, f"seed-{i}", tomorrow.isoformat(), court["id"]),
            )
            for slot in store.slots_for(store.parse_time("21:00"), 90):
                conn.execute(
                    "INSERT INTO reservations (resource_id, day, slot, reference) VALUES (?, ?, ?, ?)",
                    (court["id"], tomorrow.isoformat(), slot, reference),
                )
        conn.execute(
            """INSERT INTO bookings (reference, idem_key, kind, status, date, start_time,
                   duration_minutes, court_id, coach_id, clinic_id, player_name, phone,
                   players, level, price, created_at)
               VALUES ('PDL-EVAL1', 'eval-1', 'court', 'confirmed', ?, '12:00', 90, 'C3', NULL,
                       NULL, 'Eval Player', '98 000 000', 4, NULL, 67.5, '2026-01-01T00:00:00')""",
            (tomorrow.isoformat(),),
        )
        for slot in store.slots_for(store.parse_time("12:00"), 90):
            conn.execute(
                "INSERT INTO reservations (resource_id, day, slot, reference) VALUES (?, ?, ?, ?)",
                ("C3", tomorrow.isoformat(), slot, "PDL-EVAL1"),
            )
    conn.close()
    print(f"seeded sandbox: 5 courts busy {tomorrow} 21:00, PDL-EVAL1 cancellable", flush=True)


# --- splitting the suite into chunks the quota can afford ------------------

def load_cases(only: list[str]) -> list[dict]:
    cases = json.loads(EVALSET.read_text(encoding="utf-8"))["eval_cases"]
    if not only:
        return cases
    known = {c["eval_id"] for c in cases}
    unknown = [name for name in only if name not in known]
    if unknown:
        raise SystemExit(f"unknown case(s): {', '.join(unknown)}\nknown: {', '.join(sorted(known))}")
    return [c for c in cases if c["eval_id"] in only]


def calls_for(case: dict, judge: bool) -> int:
    return len(case["conversation"]) * (CALLS_PER_TURN_JUDGE if judge else 1)


def chunk(cases: list[dict], budget: int, judge: bool) -> list[list[dict]]:
    """Group cases into batches that each stay inside one minute's budget."""
    if budget <= 0:
        return [cases]
    chunks: list[list[dict]] = []
    current: list[dict] = []
    spent = 0
    for case in cases:
        cost = calls_for(case, judge)
        if current and spent + cost > budget:
            chunks.append(current)
            current, spent = [], 0
        current.append(case)
        spent += cost
    if current:
        chunks.append(current)
    return chunks


def write_chunk(cases: list[dict], index: int) -> Path:
    """An evalset file holding just these cases, so adk eval runs only them."""
    whole = json.loads(EVALSET.read_text(encoding="utf-8"))
    whole["eval_cases"] = cases
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"chunk{index}.evalset.json"
    path.write_text(json.dumps(whole, indent=2), encoding="utf-8")
    return path


# --- running one chunk -----------------------------------------------------

def tail(output: str, lines: int = 8) -> str:
    """The last few interesting lines of a chunk that scored nothing."""
    keep = [l.strip()[:160] for l in output.splitlines()
            if l.strip() and " - INFO - " not in l]
    return "\n".join("    " + l for l in keep[-lines:]) or "    (adk printed nothing)"


def daily_cap_hit(output: str) -> str:
    """The free tier also caps requests per DAY (500 per model).

    Pacing and retries are the right answer to the per-minute limit and no
    answer at all to this one: the quota comes back tomorrow. Returns how long
    Google says to wait, so the run can stop instead of burning an hour
    retrying case-runs that cannot possibly score.
    """
    if "PerDay" not in output and "per day limit exceeded" not in output:
        return ""
    found = re.search(r"Please retry in ([0-9hms.]+)", output)
    return found.group(1).split(".")[0] if found else "later"


def quota_detail(output: str) -> str:
    """Which model ran out, and what its cap is - the part worth acting on."""
    found = re.search(r"limit: (\d+), model: ([\w.-]+)", output)
    return f"{found.group(2)}, {found.group(1)} requests/day" if found else "this model"


def newest_history(after: float) -> Path | None:
    files = [p for p in HISTORY.glob("*.json") if p.stat().st_mtime >= after - 1]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def run_chunk(path: Path, env: dict, judge: bool, detailed: bool) -> tuple[Path | None, str]:
    cmd = [
        str(ROOT / ".venv" / "Scripts" / "adk.exe"), "eval", "padel_cx", str(path),
        "--config_file_path", str(HERE / ("test_config.judge.json" if judge else "test_config.json")),
        "--num_runs", "1",
        "--parallelism", "2",
    ]
    if detailed:
        cmd.append("--print_detailed_results")
    started = time.time()
    # ADK logs every model call at INFO; keep that out of the way unless the
    # chunk went wrong, where its output is the only record of why.
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                          errors="replace")
    return newest_history(started), (done.stdout or "") + (done.stderr or "")


def scored_ids(history: Path | None) -> set[str]:
    """Case ids that actually produced invocations in this history file."""
    if history is None:
        return set()
    data = json.loads(history.read_text(encoding="utf-8"))
    return {r["eval_id"] for r in data["eval_case_results"]
            if r.get("eval_metric_result_per_invocation")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1, help="run each case N times (variance)")
    parser.add_argument("--model", default="", help="override PADEL_MODEL for this run")
    parser.add_argument("--detailed", action="store_true", help="print per-invocation results")
    parser.add_argument("--judge", action="store_true",
                        help="score answers with an LLM judge instead of word overlap (2x the calls)")
    parser.add_argument("--only", default="",
                        help="comma-separated case ids to run on their own")
    parser.add_argument("--rpm", type=int, default=15,
                        help="requests-per-minute budget to stay inside (0 disables pacing)")
    parser.add_argument("--retries", type=int, default=1,
                        help="extra attempts for case-runs that come back unscored")
    args = parser.parse_args()

    only = [name.strip() for name in args.only.split(",") if name.strip()]
    cases = load_cases(only)
    seed()

    env = dict(os.environ, PADEL_DATA_DIR=str(SANDBOX))
    if args.model:
        env["PADEL_MODEL"] = args.model

    budget = int(args.rpm * BUDGET_SAFETY) if args.rpm > 0 else 0
    chunks = chunk(cases, budget, args.judge)
    total_calls = sum(calls_for(c, args.judge) for c in cases) * args.runs
    print(f"{len(cases)} case(s) x {args.runs} run(s) = ~{total_calls} model calls, "
          f"{len(chunks)} chunk(s) per run"
          + (f", paced to {args.rpm}/min" if budget else ", unpaced"), flush=True)

    shutil.rmtree(WORK, ignore_errors=True)
    manifest: list[dict] = []       # one entry per attempted case-run
    started = time.time()
    spent = 0                       # model calls issued so far

    def pace(cost: int) -> None:
        """Hold the average request rate under the budget."""
        nonlocal spent
        if budget:
            earliest = spent / args.rpm * 60.0
            wait = earliest - (time.time() - started)
            if wait > 1:
                print(f"  pacing: {wait:.0f}s to stay under {args.rpm}/min", flush=True)
                time.sleep(wait)
        spent += cost

    stopped = ""
    for run_index in range(args.runs):
        if stopped:
            break
        for i, group in enumerate(chunks):
            ids = [c["eval_id"] for c in group]
            pace(sum(calls_for(c, args.judge) for c in group))
            label = f"run {run_index + 1}/{args.runs} chunk {i + 1}/{len(chunks)}"
            print(f"{label}: {', '.join(ids)}", flush=True)
            history, output = run_chunk(write_chunk(group, i), env, args.judge, args.detailed)
            done = scored_ids(history)
            for case_id in ids:
                manifest.append({"case": case_id, "run": run_index,
                                 "file": str(history) if history else "",
                                 "scored": case_id in done})
            missing = [c for c in ids if c not in done]
            if missing:
                print(f"  unscored: {', '.join(missing)}", flush=True)
                stopped = daily_cap_hit(output)
                if stopped:
                    print(f"  DAILY free-tier quota spent ({quota_detail(output)}) - it "
                          f"returns in {stopped}. Stopping here; what already scored is "
                          f"still reported.", flush=True)
                    break
                print(tail(output), flush=True)

    # Anything that scored nothing was starved, not wrong: give it another go -
    # unless the daily quota is gone, where another go cannot help.
    for attempt in range(0 if stopped else args.retries):
        gaps = [e for e in manifest if not e["scored"]]
        if not gaps:
            break
        print(f"\nretry {attempt + 1}: {len(gaps)} unscored case-run(s)", flush=True)
        for entry in gaps:
            case = next(c for c in cases if c["eval_id"] == entry["case"])
            pace(calls_for(case, args.judge))
            history, output = run_chunk(write_chunk([case], 99), env, args.judge, args.detailed)
            if entry["case"] in scored_ids(history):
                entry.update(file=str(history), scored=True)
                print(f"  {entry['case']}: scored on retry", flush=True)
            else:
                print(f"  {entry['case']}: still unscored", flush=True)
                stopped = daily_cap_hit(output)
                if stopped:
                    print(f"  DAILY free-tier quota spent ({quota_detail(output)}) - it "
                          f"returns in {stopped}. Stopping the retries.", flush=True)
                    break
                print(tail(output), flush=True)

    if stopped:
        scored_runs = sum(1 for e in manifest if e["scored"])
        print(f"\nstopped early: {scored_runs} of {len(manifest)} attempted case-runs "
              f"scored before the daily quota ran out", flush=True)

    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.rmtree(WORK, ignore_errors=True)
    return subprocess.call(
        [sys.executable, str(HERE / "report.py"), "--manifest", str(MANIFEST)], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
