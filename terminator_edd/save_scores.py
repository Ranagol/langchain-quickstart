# EDD: writes all scores of one run into a file, so that we can compare them with a later run.
#
# The file is easy to read: every question, with its four scores below it.

import json
from pathlib import Path

from deepeval.evaluate.types import EvaluationResult

SCORES_FOLDER = Path("terminator_edd/scores")


def save_scores(
        evaluation_result: EvaluationResult,
        run_name: str
) -> None:
    scores_by_question = collect_scores(evaluation_result)

    SCORES_FOLDER.mkdir(exist_ok=True)
    scores_file = SCORES_FOLDER / f"{run_name}.json"
    scores_file.write_text(json.dumps(scores_by_question, indent=4), encoding="utf-8")
    print(f"\nSAVE: scores saved in {scores_file}")


# One test result = one question. Inside it, metrics_data has one entry for every metric.
def collect_scores(evaluation_result: EvaluationResult) -> dict[str, dict[str, float | None]]:
    scores_by_question = {}
    for test_result in evaluation_result.test_results:
        question = str(test_result.input)
        scores_by_question[question] = {}
        for metric_data in test_result.metrics_data or []:
            scores_by_question[question][metric_data.name] = metric_data.score
    return scores_by_question
