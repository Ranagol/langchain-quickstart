# EDD: writes the results of one run into a file, so that we can compare them with a later run.
#
# The file has three parts:
#   settings:       how the RAG and the judge were set up in this run
#   average_scores: the average of every metric over all questions
#   questions:      every question, with the expected answer, the actual answer, the scores with the
#                   judge's reasons, and the chunks that the RAG found

import json
from pathlib import Path

from deepeval.evaluate.types import EvaluationResult

SCORES_FOLDER = Path("terminator_edd/scores")


def save_scores(
        evaluation_result: EvaluationResult,
        run_settings: dict,
        run_name: str
) -> None:
    results_by_question = collect_question_results(evaluation_result)
    run_results = {
        "settings": run_settings,
        "average_scores": calculate_average_scores(results_by_question),
        "questions": results_by_question,
    }

    SCORES_FOLDER.mkdir(exist_ok=True)
    scores_file = SCORES_FOLDER / f"{run_name}.json"
    scores_file.write_text(json.dumps(run_results, indent=4), encoding="utf-8")
    print(f"\nSAVE: scores saved in {scores_file}")


# One test result = one question. Inside it, metrics_data has one entry for every metric.
def collect_question_results(evaluation_result: EvaluationResult) -> dict[str, dict]:
    results_by_question = {}
    for test_result in evaluation_result.test_results:
        question = str(test_result.input)

        scores = {}
        for metric_data in test_result.metrics_data or []:
            scores[metric_data.name] = {
                "score": metric_data.score,
                "reason": metric_data.reason,
            }

        results_by_question[question] = {
            "expected_answer": test_result.expected_output,
            "actual_answer": test_result.actual_output,
            "scores": scores,
            "retrieved_chunks": test_result.retrieval_context,
        }
    return results_by_question


def calculate_average_scores(results_by_question: dict[str, dict]) -> dict[str, float]:
    # First collect the scores of every metric in its own list, for example "Faithfulness": [1.0, 0.5]
    scores_by_metric = {}
    for question_result in results_by_question.values():
        for metric_name, metric_result in question_result["scores"].items():
            if metric_name not in scores_by_metric:
                scores_by_metric[metric_name] = []
            scores_by_metric[metric_name].append(metric_result["score"])

    average_scores = {}
    for metric_name, scores in scores_by_metric.items():
        average_scores[metric_name] = round(sum(scores) / len(scores), 2)
    return average_scores
