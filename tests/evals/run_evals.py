"""Run the eval suite against a freshly seeded sandbox club.

Every run starts from the same world, so results are comparable:
  * all five courts are busy tomorrow at 21:00 (the "offer alternatives" case)
  * PDL-EVAL1 exists and is cancellable (the cancellation case)

Usage:
    .venv/Scripts/python.exe tests/evals/run_evals.py            # one run
    .venv/Scripts/python.exe tests/evals/run_evals.py --runs 3   # variance
    .venv/Scripts/python.exe tests/evals/run_evals.py --model gemini-3-flash-preview
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SANDBOX = HERE / ".sandbox"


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
    print(f"seeded sandbox: 5 courts busy {tomorrow} 21:00, PDL-EVAL1 cancellable")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1, help="run each case N times (variance)")
    parser.add_argument("--model", default="", help="override PADEL_MODEL for this run")
    parser.add_argument("--detailed", action="store_true", help="print per-invocation results")
    parser.add_argument("--judge", action="store_true",
                        help="score answers with an LLM judge instead of word overlap (more API calls)")
    args = parser.parse_args()

    seed()
    env = dict(os.environ, PADEL_DATA_DIR=str(SANDBOX))
    if args.model:
        env["PADEL_MODEL"] = args.model

    cmd = [
        str(ROOT / ".venv" / "Scripts" / "adk.exe"), "eval", "padel_cx",
        str(HERE / "booking.evalset.json"),
        "--config_file_path", str(HERE / ("test_config.judge.json" if args.judge else "test_config.json")),
        "--num_runs", str(args.runs),
        # The AI Studio free tier allows 15 requests per minute; more lanes than
        # this just spends the run on 429 backoff.
        "--parallelism", "2",
    ]
    if args.detailed:
        cmd.append("--print_detailed_results")
    print("$ " + " ".join(cmd[1:]) + "\n")
    return subprocess.call(cmd, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
