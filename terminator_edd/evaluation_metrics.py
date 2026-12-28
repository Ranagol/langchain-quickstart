# The metrics of the evaluation: a judge (another LLM call) scores every test case with five metrics.
# All scores go from 0 to 1. A score below the passing score (threshold) means: test failed.

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import OpenRouterModel
from deepeval.test_case import SingleTurnParams
from run_settings import CORRECTNESS_STEPS, JUDGE_MODEL_NAME, PENALIZE_AMBIGUOUS_CLAIMS

# The passing scores: a lower score means "test failed". The worse the mistake, the higher the limit.
# They only decide between passed and failed. They don't change the scores.
FAITHFULNESS_PASSING_SCORE = 0.9  # the strictest one: an invented answer is the worst mistake
CORRECTNESS_PASSING_SCORE = 0.8  # the final result, but the judge only estimates this score
CONTEXTUAL_RECALL_PASSING_SCORE = 0.8  # without the right information, the answer can't be complete
ANSWER_RELEVANCY_PASSING_SCORE = 0.7  # one unnecessary sentence is not a disaster
CONTEXTUAL_PRECISION_PASSING_SCORE = 0.6  # the model reads all chunks, so their order matters less

judge_model = OpenRouterModel(model=JUDGE_MODEL_NAME)


def create_metrics() -> list[BaseMetric]:
    return [
        # RETRIEVAL: did we find the right chunks?
        # Are the useful chunks above the useless ones?
        ContextualPrecisionMetric(threshold=CONTEXTUAL_PRECISION_PASSING_SCORE, model=judge_model),
        # Do the chunks contain everything that is in the correct answer?
        ContextualRecallMetric(threshold=CONTEXTUAL_RECALL_PASSING_SCORE, model=judge_model),

        # GENERATION: did the chat model write a good answer?
        # Is the answer based on the chunks? By default, only a contradiction lowers the score. With
        # penalize_ambiguous_claims, a claim that the chunks don't clearly support lowers it too. So we
        # can notice when the model uses its own knowledge.
        FaithfulnessMetric(
            threshold=FAITHFULNESS_PASSING_SCORE,
            model=judge_model,
            penalize_ambiguous_claims=PENALIZE_AMBIGUOUS_CLAIMS,
        ),
        # Does the answer talk about the question?
        AnswerRelevancyMetric(threshold=ANSWER_RELEVANCY_PASSING_SCORE, model=judge_model),

        # THE FINAL RESULT: is the answer correct and complete?
        # The only metric that compares the actual answer with the expected answer.
        GEval(
            name="Correctness",
            evaluation_steps=CORRECTNESS_STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=CORRECTNESS_PASSING_SCORE,
            model=judge_model,
        ),
    ]
