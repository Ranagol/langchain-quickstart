from deepeval import evaluate
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import OpenRouterModel
from deepeval.test_case import LLMTestCase

# 1. The goldens: questions with the correct answers, written by hand
goldens = [
    Golden(
        input="Who wrote The Art of War?",
        expected_output="Sun Tzu wrote The Art of War.",
        multimodal=False,  # text only, no images
    ),
    Golden(
        input="Which elements did Marie Curie discover?",
        expected_output="She discovered polonium and radium.",
        multimodal=False,
    ),
]

 # 2. The dataset: a container for the goldens
dataset = EvaluationDataset(goldens=goldens)

# This code simulates the retrieval step of a RAG
simulated_search_results = {
    goldens[0].input: [ # "Who wrote The Art of War?",
        "The Art of War was written by Sun Tzu.",
    ],
    goldens[1].input: [ # "Which elements did Marie Curie discover?"
        "Marie Curie was born in Warsaw.",  # useless RAG chunk in first place: bad search
        "Marie Curie discovered polonium and radium in 1898.", #  usefull chunk in second place
    ],
}

# Simulation: the answers of our LLM
simulated_answers = {
    goldens[0].input: "Sun Tzu wrote The Art of War.",
    # The second year is wrong on purpose
    goldens[1].input: "She discovered polonium in 1898 and radium in 1950.",
}

# The judge: the LLM that gives the scores
judge_model = OpenRouterModel(model="anthropic/claude-sonnet-5.5")

# The four RAG metrics. A score below the threshold means: test failed.
metrics = [
    # Did we find the right texts?
    ContextualPrecisionMetric(threshold=0.8, model=judge_model),  # useful texts at the top?
    ContextualRecallMetric(threshold=0.8, model=judge_model),  # found everything we need?
    # Did the LLM write a good answer?
    FaithfulnessMetric(threshold=0.8, model=judge_model),  # no contradiction with the texts?
    AnswerRelevancyMetric(threshold=0.8, model=judge_model),  # does it answer the question?
]

# 3. The test cases: golden + the real answer of our app
def main() -> None:
    
    for golden in goldens:
        test_case = LLMTestCase(
            input=golden.input,
            expected_output=golden.expected_output,
            # Here we ask our LLM, and put the response into the actual_output property
            actual_output=ask_my_app(golden.input),
            # The texts that our search found. The metrics need them.
            retrieval_context=list(simulated_search_results[golden.input]),
        ) 

        # Now the LLM answer will be stored in our dataset
        dataset.add_test_case(test_case)

    print(dataset.test_cases)

    # 4. The evaluation: the judge scores every test case with every metric
    evaluate(test_cases=dataset.test_cases, metrics=metrics)


def ask_my_app(question: str) -> str:
    # Replace this with a call to your real LLM app
    return simulated_answers[question]


main()