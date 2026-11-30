"""Turn an ADK eval run into a readable report.

`adk eval` prints pass/fail counts; this prints what actually happened - which
case failed, what the agent was expected to call, what it called instead, and
what it said. It also reports turn latency, which ADK records per invocation
(total, model, tools).

Read that latency for what it is: time to a *finished* answer. It is dominated
by how long the answer is, not by how long the agent made anyone wait - a turn
of fourteen seconds measured here is roughly one second of silence and then
thirteen seconds of speech. The number a phone call lives or dies on is the
silence before the first audio, and only the voice suite can measure that.

It distinguishes two things `adk eval` reports as one. A case that produced
invocations and missed a threshold FAILED: the agent behaved wrongly. A case
that produced no invocations at all was never scored - on a free-tier key that
means the quota ran out mid-run - and it is reported as ERROR, outside the
pass/fail denominator, because counting it as a behaviour failure would be a
lie about the agent.

Usage:
    .venv/Scripts/python.exe tests/evals/report.py                    # latest run
    .venv/Scripts/python.exe tests/evals/report.py path/to/*.json     # these files
    .venv/Scripts/python.exe tests/evals/report.py --manifest tests/evals/.last_run.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HISTORY = ROOT / "padel_cx" / ".adk" / "eval_history"


@lru_cache(maxsize=None)
def results_in(path: str) -> tuple[dict, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(data["eval_case_results"])


def latest() -> Path:
    files = list(HISTORY.glob("*.json"))
    if not files:
        raise SystemExit(f"no eval runs found in {HISTORY}")
    return max(files, key=lambda p: p.stat().st_mtime)


def answer_score(result: dict) -> str:
    """How the answer itself was scored, under whichever metric was configured.

    `--judge` swaps ROUGE word overlap for an LLM judge, so the column has to
    say which one produced the number - 0.45 means "phrased it differently"
    from ROUGE and "the judge half-agreed" from the judge.
    """
    scores = {m["metric_name"]: m.get("score")
              for m in result.get("overall_eval_metric_results", [])}
    for name, label in (("final_response_match_v2", "judge"),
                        ("response_match_score", "rouge")):
        if scores.get(name) is not None:
            return f"{label} {scores[name]:.2f}"
    return "answer not scored"


def cost_of(result: dict) -> tuple[float, float]:
    """Tokens and model calls for one case-run, as ADK counted them."""
    scores = {m["metric_name"]: m.get("score")
              for m in result.get("overall_eval_metric_results", [])}
    return scores.get("token_usage_v1") or 0.0, scores.get("inference_call_count_v1") or 0.0


def scored(result: dict) -> bool:
    """A case-run scored something only if it produced invocations."""
    return bool(result.get("eval_metric_result_per_invocation"))


def attempts_from_manifest(path: Path) -> list[dict]:
    """One attempt per case-run the runner recorded, in the order it ran them."""
    attempts = []
    for entry in json.loads(path.read_text(encoding="utf-8")):
        result = None
        if entry.get("file"):
            for candidate in results_in(entry["file"]):
                if candidate["eval_id"] == entry["case"]:
                    result = candidate
                    break
        attempts.append({"case": entry["case"], "run": entry.get("run", 0), "result": result})
    return attempts


def attempts_from_files(paths: list[Path]) -> list[dict]:
    attempts = []
    for path in paths:
        for result in results_in(str(path)):
            attempts.append({"case": result["eval_id"],
                             "run": result.get("repetition_index", 0),
                             "result": result})
    return attempts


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
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", help="eval history files (default: the latest)")
    parser.add_argument("--manifest", default="", help="a run manifest written by run_evals.py")
    args = parser.parse_args()

    if args.manifest:
        attempts = attempts_from_manifest(Path(args.manifest))
        source = Path(args.manifest).name
    else:
        paths = [Path(p) for p in args.paths] or [latest()]
        attempts = attempts_from_files(paths)
        source = ", ".join(p.name for p in paths)

    durations: list[float] = []
    model_times: list[float] = []
    tokens: list[float] = []
    calls: list[float] = []
    failures = []

    # Keep the suite's own order, and group the repeats of a case together.
    order: list[str] = []
    by_case: dict[str, list[dict]] = {}
    for attempt in attempts:
        if attempt["case"] not in by_case:
            order.append(attempt["case"])
            by_case[attempt["case"]] = []
        by_case[attempt["case"]].append(attempt)

    passed_runs = failed_runs = unscored_runs = 0
    print(f"\neval run: {source}")
    print("-" * 78)
    for case in order:
        tries = by_case[case]
        ok = [a for a in tries if a["result"] and scored(a["result"])
              and a["result"]["final_eval_status"] == 1]
        bad = [a for a in tries if a["result"] and scored(a["result"])
               and a["result"]["final_eval_status"] != 1]
        missing = [a for a in tries if not (a["result"] and scored(a["result"]))]
        passed_runs += len(ok)
        failed_runs += len(bad)
        unscored_runs += len(missing)

        if bad:
            label = "FAIL "
        elif not ok:
            label = "ERROR"
        else:
            label = "PASS "
        count = f"{len(ok)}/{len(ok) + len(bad)}" if len(tries) > 1 else ""
        note = f"  ({len(missing)} unscored)" if missing else ""

        shown = (ok + bad)[-1]["result"] if (ok or bad) else None
        scores = {m["metric_name"]: m.get("score")
                  for m in (shown or {}).get("overall_eval_metric_results", [])}
        traj = scores.get("tool_trajectory_avg_score")
        detail = ("not scored - the run produced no invocations"
                  if shown is None else
                  f"trajectory {traj if traj is None else f'{traj:.2f}'}   "
                  f"{answer_score(shown)}")
        print(f"{label} {case:38} {count:5} {detail}{note}")

        for attempt in ok + bad:
            result = attempt["result"]
            spent, inferences = cost_of(result)
            if spent:
                tokens.append(spent)
                calls.append(inferences)
            for turn in result["eval_metric_result_per_invocation"]:
                actual, expected = turn["actual_invocation"], turn["expected_invocation"]
                if actual.get("duration"):
                    durations.append(actual["duration"])
                if actual.get("model_duration"):
                    model_times.append(actual["model_duration"])
                if result["final_eval_status"] != 1:
                    missed = [m["metric_name"] for m in turn["eval_metric_results"]
                              if m.get("score") is not None and m.get("threshold") is not None
                              and m["score"] < m["threshold"]]
                    if missed:
                        failures.append((case, expected, actual, missed))

    if failures:
        print("\nfailures in detail")
        print("-" * 78)
        for case, expected, actual, missed in failures:
            want, got = tools_of(expected), tools_of(actual)
            # A turn only reaches this list if some metric was below its
            # threshold. When the tools match, the answer is what failed - and
            # that is exactly the case the judge exists to catch, so print it.
            same = want == got
            print(f"\n{case}   below threshold: {', '.join(missed)}")
            print(f"  user      : {said_by_user(expected)}")
            print(f"  expected  : {want or '(no tool call)'}")
            print(f"  actual    : {got or '(no tool call)'}"
                  + ("   <- right tools; the answer is what failed" if same else ""))
            print(f"  reference : {text_of(expected)[:400]}")
            print(f"  agent said: {text_of(actual)[:400]}")

    print("\n" + "-" * 78)
    graded = passed_runs + failed_runs
    print(f"{passed_runs}/{graded} case-runs passed", end="")
    if unscored_runs:
        print(f"  -  {unscored_runs} not scored (no invocations; free-tier quota, "
              f"not the agent)", end="")
    print(f"  [{len(order)} case(s)]")
    if durations:
        ordered = sorted(durations)
        p95 = ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)]
        slow = sum(1 for d in ordered if d > 10)
        print(f"turn latency: p50 {statistics.median(ordered):.2f}s  p95 {p95:.2f}s  "
              f"(model {statistics.median(model_times):.2f}s median) over {len(ordered)} turns")
        print(f"note: {slow} of {len(ordered)} turns took over 10s. This is the whole "
              f"turn, which is mostly the length of the answer: on the voice path the "
              f"same turn is about a second of waiting and then ten of talking. For "
              f"what a caller actually feels, see tests/voice.")
    if tokens:
        print(f"cost per case-run: {statistics.median(tokens):.0f} tokens median, "
              f"{statistics.median(calls):.1f} model calls "
              f"({sum(tokens) / 1000:.1f}k tokens for this run)")

    if failed_runs:
        return 1
    return 2 if unscored_runs else 0


if __name__ == "__main__":
    raise SystemExit(main())
