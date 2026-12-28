# The metrics of the evaluation: a judge (another LLM call) scores every test case with five metrics.
# All scores go from 0 to 1. A score below the threshold means: test failed.

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import OpenRouterModel
from deepeval.test_case import SingleTurnParams

JUDGE_MODEL_NAME = "anthropic/claude-haiku-5.5"
PASSING_SCORE = 0.8
PENALIZE_AMBIGUOUS_CLAIMS = True  # makes the faithfulness metric stricter, see below

# What the judge has to do for the correctness metric, in our own words. GEval could write these steps
# itself, but then they could be different in every run, and we could not compare the scores.
CORRECTNESS_STEPS = [
    "List all facts in the expected output.",
    "Check for every fact whether the actual output contains it too. Different words are fine.",
    "Lower the score for every missing fact, in proportion to the number of facts.",
    "Lower the score strongly if the actual output contradicts the expected output.",
    "Do not lower the score for extra details that do not contradict the expected output.",
    "If the expected output is \"I don't know\", give the full score only if the actual output also says "
    "that it does not know.",
]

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
        penalize_ambiguous_claims=PENALIZE_AMBIGUOUS_CLAIMS,
    ),
    # Does the answer talk about the question?
    AnswerRelevancyMetric(threshold=PASSING_SCORE, model=judge_model),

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
        threshold=PASSING_SCORE,
        model=judge_model,
    ),
]
