# Saves one run of the evaluation into a file, so that we can compare it with other runs later.
#
# The file has four parts:
#   what_was_changed   your own words: what did you change since the last run?
#   settings           models, prompts and tool descriptions of this run
#   scores             the three scores, from 0 to 1
#   results            every test case, with the tool calls, the answer and the checks

import json
from pathlib import Path

RUNS_FOLDER = Path("tool_evaluation_manual/runs")


def save_run(
        run_name: str,
        what_was_changed: str,
        settings: dict,
        scores: dict[str, float],
        results: list[dict]
) -> None:
    run = {
        "run_name": run_name,
        "what_was_changed": what_was_changed,
        "settings": settings,
        "scores": scores,
        "results": results,
    }
    RUNS_FOLDER.mkdir(exist_ok=True)
    run_file = RUNS_FOLDER / f"{run_name}.json"
    run_file.write_text(json.dumps(run, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"\nThis run is saved in {run_file}")
