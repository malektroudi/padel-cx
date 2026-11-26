"""Turn the latest ADK eval run into a readable report.

`adk eval` prints pass/fail counts; this prints what actually happened - which
case failed, what the agent was expected to call, what it called instead, and
what it said. It also reports turn latency, which ADK records per invocation
(total, model, tools).

Usage:  .venv/Scripts/python.exe tests/evals/report.py [path/to/*.evalset_result.json]
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HISTORY = ROOT / "padel_cx" / ".adk" / "eval_history"


def latest() -> Path:
    files = glob.glob(str(HISTORY / "*.json"))
    if not files:
        raise SystemExit(f"no eval runs found in {HISTORY}")
    return Path(max(files, key=os.path.getmtime))


def tools_of(invocation: dict) -> list[str]:
    """Tool names for a turn.

    Expected invocations carry ``tool_uses``; the actual run is saved as a list
    of events instead, so the calls have to be pulled out of those.
    """
    data = invocation.get("intermediate_data") or {}
    if data.get("tool_uses"):
        return [t["name"] for t in data["tool_uses"]]
    names = []
    for event in data.get("invocation_events") or []:
        for part in ((event.get("content") or {}).get("parts") or []):
            if part.get("function_call"):
                names.append(part["function_call"]["name"])
    return names


def text_of(invocation: dict) -> str:
    parts = ((invocation.get("final_response") or {}).get("parts") or [{}])
    return " ".join(p.get("text", "") for p in parts).strip()


def said_by_user(invocation: dict) -> str:
    parts = ((invocation.get("user_content") or {}).get("parts") or [{}])
    return " ".join(p.get("text", "") for p in parts).strip()


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest()
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data["eval_case_results"]

    durations: list[float] = []
    model_times: list[float] = []
    failures = []

    print(f"\neval run: {path.name}")
    print("-" * 78)
    for result in results:
        passed = result["final_eval_status"] == 1
        scores = {m["metric_name"]: m.get("score") for m in result["overall_eval_metric_results"]}
        traj = scores.get("tool_trajectory_avg_score")
        resp = scores.get("response_match_score")
        print(f"{'PASS' if passed else 'FAIL'}  {result['eval_id']:38} "
              f"trajectory {traj if traj is None else f'{traj:.2f}'}   response {resp if resp is None else f'{resp:.2f}'}")
        for turn in result["eval_metric_result_per_invocation"]:
            actual, expected = turn["actual_invocation"], turn["expected_invocation"]
            if actual.get("duration"):
                durations.append(actual["duration"])
            if actual.get("model_duration"):
                model_times.append(actual["model_duration"])
            if not passed:
                missed = [m["metric_name"] for m in turn["eval_metric_results"]
                          if m.get("score") is not None and m.get("threshold") is not None
                          and m["score"] < m["threshold"]]
                if missed:
                    failures.append((result["eval_id"], expected, actual, missed))

    if failures:
        print("\nfailures in detail")
        print("-" * 78)
        for eval_id, expected, actual, missed in failures:
            want, got = tools_of(expected), tools_of(actual)
            if want == got:
                continue  # this turn was fine; another turn in the case failed
            print(f"\n{eval_id}")
            print(f"  user      : {said_by_user(expected)}")
            print(f"  reference : {text_of(expected)[:160]}")
            print(f"  expected  : {want or '(no tool call)'}")
            print(f"  actual    : {got or '(no tool call)'}")
            print(f"  agent said: {text_of(actual)[:220]}")

    passed = sum(1 for r in results if r["final_eval_status"] == 1)
    print("\n" + "-" * 78)
    print(f"{passed}/{len(results)} cases passed")
    if durations:
        ordered = sorted(durations)
        p95 = ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)]
        print(f"turn latency: p50 {statistics.median(ordered):.2f}s  p95 {p95:.2f}s  "
              f"(model {statistics.median(model_times):.2f}s median) over {len(ordered)} turns")
        print("note: free-tier 429 retries inflate the tail; p50 is the honest number")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
