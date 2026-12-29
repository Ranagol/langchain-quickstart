# Compares all saved runs. Did our changes make the agent better or worse?
#
# Small differences can be luck: an LLM can answer differently every time, even if we change nothing.

import json

from tool_evaluation_manual.print_results import print_title
from tool_evaluation_manual.save_run import RUNS_FOLDER


# The file names start with the date, so sorted() puts the oldest run first. This is our baseline.
def load_all_runs() -> list[dict]:
    all_runs = []
    for run_file in sorted(RUNS_FOLDER.glob("*.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        all_runs.append(run)
    return all_runs


# One line for every run. The number in brackets is the difference to the baseline, in percentage points.
def print_scores_of_all_runs(all_runs: list[dict]) -> None:
    print_title("ALL RUNS: the scores, compared with the first run (baseline)")
    # :<18 fills the text up to 18 characters, so that the columns are aligned
    print(f"{'Run':<18}{'Tool':<13}{'Parameters':<13}{'Answer':<13}What was changed")

    baseline_scores = all_runs[0]["scores"]
    for run in all_runs:
        line = f"{run['run_name']:<18}"
        for score_name, score in run["scores"].items():
            difference = round((score - baseline_scores[score_name]) * 100)
            # :+d always shows the sign, for example +7 or -7
            score_text = f"{score:.0%} ({difference:+d})"
            line += f"{score_text:<13}"
        print(line + run["what_was_changed"])


# What did every change do? Here we compare every run with the run before it.
def print_changes_between_runs(all_runs: list[dict]) -> None:
    print_title("WHAT DID EVERY CHANGE DO? Every run, compared with the run before it")
    if len(all_runs) == 1:
        print("This is the first run, so there is nothing to compare yet.")

    for run_number in range(1, len(all_runs)):
        previous_run = all_runs[run_number - 1]
        run = all_runs[run_number]
        print(f"\n{previous_run['run_name']} -> {run['run_name']}")
        print(f"  Your note: {run['what_was_changed']}")
        print_changed_settings(previous_run["settings"], run["settings"])
        print_changed_results(previous_run["results"], run["results"])


# Finds changed settings by itself, in case the note is missing or incomplete.
def print_changed_settings(
        previous_settings: dict,
        settings: dict
) -> None:
    for setting_name, value in settings.items():
        previous_value = previous_settings.get(setting_name)
        if value != previous_value:
            print(f"  Changed setting: {setting_name}")
            print(f"    before: {previous_value}")
            print(f"    after:  {value}")


# Shows which questions are fixed (FAIL -> PASS), and which are broken now (PASS -> FAIL).
def print_changed_results(
        previous_results: list[dict],
        results: list[dict]
) -> None:
    previous_result_per_question = {}
    for previous_result in previous_results:
        previous_result_per_question[previous_result["query"]] = previous_result

    for result in results:
        # An empty result if this question is new: then there is nothing to compare
        previous_result = previous_result_per_question.get(result["query"], {})
        for check_name in ["tool_correct", "params_correct", "answer_good"]:
            before = previous_result.get(check_name)
            after = result[check_name]
            if before is False and after is True:
                print(f"  FIXED   {check_name:<15} {result['query'][:60]}")
            if before is True and after is False:
                print(f"  BROKEN  {check_name:<15} {result['query'][:60]}")
