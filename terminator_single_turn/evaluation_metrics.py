# The metrics of the evaluation: a judge (another LLM call) scores every test case with four metrics.
# All scores go from 0 to 1. A score below the threshold means: test failed.

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import OpenRouterModel

JUDGE_MODEL_NAME = "anthropic/claude-haiku-5.5"
PASSING_SCORE = 0.8

judge_model = OpenRouterModel(model=JUDGE_MODEL_NAME)

metrics = [
    # RETRIEVAL: did we find the right chunks?
    # Are the useful chunks above the useless ones?
    ContextualPrecisionMetric(threshold=PASSING_SCORE, model=judge_model),
    # Do the chunks contain everything that is in the correct answer?
    ContextualRecallMetric(threshold=PASSING_SCORE, model=judge_model),

    # GENERATION: did the chat model write a good answer?
    # Is the answer based on the chunks? By default, only a contradiction lowers the score. With
    # penalize_ambiguous_claims, a claim that the chunks don't clearly support lowers it too. So we
    # can notice when the model uses its own knowledge.
    FaithfulnessMetric(
        threshold=PASSING_SCORE,
        model=judge_model,
        penalize_ambiguous_claims=True,
    ),
    # Does the answer talk about the question?
    AnswerRelevancyMetric(threshold=PASSING_SCORE, model=judge_model),
]
