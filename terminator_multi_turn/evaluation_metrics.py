# The metrics of the evaluation: a judge (another LLM) scores every conversation with four metrics.
# All scores go from 0 to 1. A score below the threshold means: test failed.
#
# Single turn: one test case = one question and one answer (LLMTestCase).
# Multi-turn:  one test case = one whole conversation (ConversationalTestCase).

from deepeval.metrics import (
    TurnContextualPrecisionMetric,
    TurnContextualRecallMetric,
    TurnFaithfulnessMetric,
    TurnRelevancyMetric,
)
from deepeval.models import OpenRouterModel

JUDGE_MODEL_NAME = "anthropic/claude-haiku-5.5"
PASSING_SCORE = 0.8

judge_model = OpenRouterModel(model=JUDGE_MODEL_NAME)

metrics = [
    # RETRIEVAL: did we find the right chunks?
    # Are the useful chunks above the useless ones?
    TurnContextualPrecisionMetric(threshold=PASSING_SCORE, model=judge_model),
    # Do the chunks contain everything that is in the expected outcome? DeepEval checks this after
    # every question, always with the whole expected outcome. After the first question, the chunks for
    # the later questions are still missing. So this score can be low, even when the search works well.
    TurnContextualRecallMetric(threshold=PASSING_SCORE, model=judge_model),

    # GENERATION: did the chat model write good answers?
    # Are the answers based on the chunks? With penalize_ambiguous_claims, a claim that the chunks
    # don't clearly support lowers the score too. So we can notice when the model uses its own knowledge.
    TurnFaithfulnessMetric(
        threshold=PASSING_SCORE,
        model=judge_model,
        penalize_ambiguous_claims=True,
    ),
    # Does every answer fit the conversation before it? An answer about the T-800 is wrong here, if
    # "it" meant the T-1000.
    TurnRelevancyMetric(threshold=PASSING_SCORE, model=judge_model),
]
