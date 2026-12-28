# EDD: puts the scores of this run next to the baseline scores. Did our change help?

import json

from save_scores import SCORES_FOLDER

# The judge does not give exactly the same score every time. We ignore differences up to this size.
IGNORED_DIFFERENCE = 0.05


def compare_with_baseline(run_name: str) -> None:
    baseline_name = find_baseline_name()
    if baseline_name == run_name:
        print("\nCOMPARE: this is the first run, so it is our baseline. Nothing to compare yet.")
        return

    baseline_results = load_question_results(baseline_name)
    new_results = load_question_results(run_name)

    print(f"\nCOMPARE: {baseline_name} (baseline) -> {run_name}")
    for question in baseline_results:
        print(f"\n{question}")
        baseline_scores = baseline_results[question]["scores"]
        new_scores = new_results[question]["scores"]
        for metric_name in baseline_scores:
            baseline_score = baseline_scores[metric_name]["score"]
            new_score = new_scores[metric_name]["score"]
            verdict = judge_difference(baseline_score, new_score)
            print(f"  {metric_name:<22} {baseline_score:.2f} -> {new_score:.2f}  {verdict}")


# The baseline is our oldest run. The file names start with the date, so the oldest one comes first.
def find_baseline_name() -> str:
    scores_files = sorted(SCORES_FOLDER.glob("*.json"))
    oldest_scores_file = scores_files[0]
    return oldest_scores_file.stem  # the file name without .json


def load_question_results(run_name: str) -> dict[str, dict]:
    scores_file = SCORES_FOLDER / f"{run_name}.json"
    run_results = json.loads(scores_file.read_text(encoding="utf-8"))
    return run_results["questions"]


def judge_difference(
        baseline_score: float,
        new_score: float
) -> str:
    difference = new_score - baseline_score
    if difference > IGNORED_DIFFERENCE:
        return "BETTER"
    if difference < -IGNORED_DIFFERENCE:
        return "WORSE"
    return "same"
