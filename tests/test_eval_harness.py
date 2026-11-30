"""The eval harness's own logic, checked without an API key or a model call.

The eval suite needs a key, so CI cannot run it. The decisions the harness
makes around that suite are plain Python, though, and they are the part that
quietly turns a quota problem into a fake behaviour failure. So they get
checked here: how the suite is split to fit a rate limit, which 429 is worth
retrying and which is not, and - most importantly - that a case-run which
produced no invocations is reported as unscored rather than failed.

Run:  .venv/Scripts/python.exe tests/test_eval_harness.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CHECKS: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    CHECKS.append((bool(ok), label))
    print(f"{'PASS' if ok else 'FAIL'}  {label}")


def load(name: str):
    """Import one of the eval scripts by path - they are scripts, not a package."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / "evals" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A real 429 from the free tier, trimmed. Two different limits, one status code.
PER_MINUTE = (
    "google.genai.errors.ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, "
    "'message': 'Quota exceeded for metric: generativelanguage.googleapis.com/"
    "generate_content_free_tier_requests_per_model_per_minute, limit: 15', "
    "'details': [{'violations': [{'quotaId': "
    "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}]}}"
)
PER_DAY = (
    "google.genai.errors.ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'code': 429, "
    "'message': 'Quota exceeded for metric: generativelanguage.googleapis.com/"
    "generate_content_free_tier_requests, limit: 500, model: gemini-3.5-flash-lite, "
    "description: Generate content requests per day limit exceeded on Free Tier. "
    "Please retry in 17h28m23.554861478s.', 'details': [{'violations': [{'quotaId': "
    "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}]}}"
)


def fake_case(name: str, turns: int) -> dict:
    return {"eval_id": name, "conversation": [{"user_content": {}} for _ in range(turns)]}


def main() -> int:
    runner = load("run_evals")
    report = load("report")

    # --- splitting the suite to fit a per-minute budget -------------------

    cases = [fake_case(f"c{i}", 1) for i in range(10)]
    groups = runner.chunk(cases, budget=4, judge=False)
    check([len(g) for g in groups] == [4, 4, 2], "chunks fill the budget and no more")
    check(sum(len(g) for g in groups) == 10, "every case lands in exactly one chunk")

    check(runner.calls_for(fake_case("x", 3), judge=False) == 3,
          "a three-turn case costs three model calls")
    check(runner.calls_for(fake_case("x", 3), judge=True) == 6,
          "the judge doubles a case's cost")

    judged = runner.chunk([fake_case(f"c{i}", 1) for i in range(6)], budget=4, judge=True)
    check([len(g) for g in judged] == [2, 2, 2], "a judged run gets smaller chunks")

    big = runner.chunk([fake_case("long", 5)], budget=4, judge=False)
    check(len(big) == 1 and len(big[0]) == 1,
          "a case costlier than the whole budget still runs, alone")
    check(len(runner.chunk(cases, budget=0, judge=False)) == 1,
          "--rpm 0 runs the suite in one unpaced chunk")

    # --- which 429 is worth retrying -------------------------------------

    check(runner.daily_cap_hit(PER_MINUTE) == "",
          "a per-minute 429 is not treated as the daily cap")
    check(runner.daily_cap_hit(PER_DAY) == "17h28m23",
          "the daily cap is recognised, with the wait Google reported")
    check(runner.daily_cap_hit("") == "", "clean output is not mistaken for a quota error")
    check(runner.daily_cap_hit("some other failure") == "",
          "an unrelated failure is not mistaken for the daily cap")
    check(runner.quota_detail(PER_DAY) == "gemini-3.5-flash-lite, 500 requests/day",
          "the stop message names the model that ran out and its cap")
    check(runner.quota_detail("no numbers here") == "this model",
          "a quota error without a stated limit still reads sensibly")

    # --- the line between 'wrong' and 'never scored' ----------------------

    scored_case = {"eval_id": "a", "final_eval_status": 1,
                   "overall_eval_metric_results": [
                       {"metric_name": "tool_trajectory_avg_score", "score": 1.0}],
                   "eval_metric_result_per_invocation": [{
                       "actual_invocation": {"duration": 2.5, "model_duration": 2.4},
                       "expected_invocation": {},
                       "eval_metric_results": [
                           {"metric_name": "tool_trajectory_avg_score",
                            "score": 1.0, "threshold": 1.0}]}]}
    failed_case = json.loads(json.dumps(scored_case))
    failed_case["eval_id"] = "b"
    failed_case["final_eval_status"] = 2
    failed_case["eval_metric_result_per_invocation"][0]["eval_metric_results"][0]["score"] = 0.0
    starved_case = {"eval_id": "c", "final_eval_status": 2,
                    "overall_eval_metric_results": [],
                    "eval_metric_result_per_invocation": []}

    check(report.scored(scored_case), "a case with invocations counts as scored")
    check(report.scored(failed_case), "a failing case counts as scored - it did behave")
    check(not report.scored(starved_case),
          "a case with no invocations counts as unscored, not as a failure")

    with tempfile.TemporaryDirectory() as tmp:
        history = Path(tmp) / "run.evalset_result.json"
        history.write_text(json.dumps(
            {"eval_case_results": [scored_case, failed_case, starved_case]}), encoding="utf-8")
        manifest = Path(tmp) / "manifest.json"
        manifest.write_text(json.dumps([
            {"case": "a", "run": 0, "file": str(history), "scored": True},
            {"case": "b", "run": 0, "file": str(history), "scored": True},
            {"case": "c", "run": 0, "file": str(history), "scored": False},
            {"case": "d", "run": 0, "file": "", "scored": False},
        ]), encoding="utf-8")

        report.results_in.cache_clear()
        attempts = report.attempts_from_manifest(manifest)
        check([a["case"] for a in attempts] == ["a", "b", "c", "d"],
              "the manifest keeps the order the runner ran the cases in")
        check(attempts[0]["result"]["eval_id"] == "a",
              "each attempt is matched to its own result in the history file")
        check(attempts[3]["result"] is None,
              "a chunk that wrote no history at all leaves its cases unscored")

        passed = [a for a in attempts
                  if a["result"] and report.scored(a["result"])
                  and a["result"]["final_eval_status"] == 1]
        failed = [a for a in attempts
                  if a["result"] and report.scored(a["result"])
                  and a["result"]["final_eval_status"] != 1]
        unscored = [a for a in attempts if not (a["result"] and report.scored(a["result"]))]
        check((len(passed), len(failed), len(unscored)) == (1, 1, 2),
              "one passed, one failed, two never scored - the denominator is 2, not 4")

    # --- a case that fails on the answer alone must still print the answer --

    with tempfile.TemporaryDirectory() as tmp:
        judged = {"eval_id": "full_slot_offers_alternatives", "final_eval_status": 2,
                  "overall_eval_metric_results": [
                      {"metric_name": "tool_trajectory_avg_score", "score": 1.0},
                      {"metric_name": "final_response_match_v2", "score": 0.0}],
                  "eval_metric_result_per_invocation": [{
                      "actual_invocation": {
                          "final_response": {"parts": [{"text": "WHAT-THE-AGENT-SAID"}]},
                          "intermediate_data": {"invocation_events": [{"content": {"parts": [
                              {"function_call": {"name": "check_availability"}}]}}]}},
                      "expected_invocation": {
                          "final_response": {"parts": [{"text": "the reference answer"}]},
                          "user_content": {"parts": [{"text": "anything free at 9pm?"}]},
                          "intermediate_data": {"tool_uses": [{"name": "check_availability"}]}},
                      "eval_metric_results": [
                          {"metric_name": "tool_trajectory_avg_score",
                           "score": 1.0, "threshold": 1.0},
                          {"metric_name": "final_response_match_v2",
                           "score": 0.0, "threshold": 0.7}]}]}
        history = Path(tmp) / "judged.json"
        history.write_text(json.dumps({"eval_case_results": [judged]}), encoding="utf-8")
        manifest = Path(tmp) / "m.json"
        manifest.write_text(json.dumps(
            [{"case": judged["eval_id"], "run": 0, "file": str(history), "scored": True}]),
            encoding="utf-8")

        report.results_in.cache_clear()
        printed = io.StringIO()
        argv = sys.argv[:]
        sys.argv = ["report.py", "--manifest", str(manifest)]
        try:
            with contextlib.redirect_stdout(printed):
                code = report.main()
        finally:
            sys.argv = argv
        shown = printed.getvalue()

        check(code == 1, "a case the judge failed makes the report exit non-zero")
        check("judge 0.00" in shown, "the judge's score is printed, not the ROUGE column")
        check("WHAT-THE-AGENT-SAID" in shown,
              "a case that failed on the answer alone still prints what the agent said")
        check("the answer is what failed" in shown,
              "the report says the tools were right and the answer was not")

    # --- the evalset must not assume a court a clinic has taken -----------

    # "Tomorrow" is a different weekday on every run, and the club's clinics
    # move with it. A case that names a court it believes is free is wrong one
    # day in seven, and the only symptom is a reference answer that stops
    # matching: the agent looks broken when it is the suite that rotted. It has
    # happened - a case named Court 1 at 18:00, the Tuesday clinic takes Court 1
    # at 19:00, and a 90-minute booking at 18:00 runs straight into it.
    #
    # So the committed evalset gets checked against the engine here, offline,
    # on whatever day CI happens to run.
    sandbox = Path(tempfile.mkdtemp(prefix="padel-evalset-check-"))
    shutil.copy(ROOT / "data" / "club.json", sandbox / "club.json")
    os.environ["PADEL_DATA_DIR"] = str(sandbox)
    from padel_cx import store

    evalset = json.loads((ROOT / "tests" / "evals" / "booking.evalset.json")
                         .read_text(encoding="utf-8"))
    named = [
        (case["eval_id"], args["court_id"], args.get("date_text") or "tomorrow",
         args["time_text"], int(args.get("duration_minutes") or 90))
        for case in evalset["eval_cases"]
        for invocation in case["conversation"]
        for use in (invocation.get("intermediate_data") or {}).get("tool_uses") or []
        for args in [use.get("args") or {}]
        if use["name"] == "book_court" and args.get("court_id")
    ]
    check(bool(named),
          "the evalset still names a specific court somewhere, so this has "
          "something to check")

    busy = [f"{court} at {when} in {eval_id}" for eval_id, court, day, when, minutes in named
            if not store.court_is_free(court, store.parse_date(day),
                                       store.parse_time(when), minutes)]
    check(not busy,
          "every court the evalset books is free at the hour it books it"
          + (f" - taken today: {'; '.join(busy)}" if busy else ""))

    failures = [label for ok, label in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failures)}/{len(CHECKS)} checks passed")
    if failures:
        print("failed: " + "; ".join(failures))
    return 1 if failures else 0


def test_eval_harness() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
