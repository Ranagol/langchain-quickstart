# Evaluate a RAG with ragas: is the answer really based on the text we retrieved?
#
# Run it from the project folder with:
#   uv run --env-file .env python -W ignore ragas_evaluation/main.py
# "-W ignore" hides warnings. The course uses older ragas functions, and ragas warns about each one.
#
# WHY: a RAG should answer from our documents. But a chat model can still invent facts, even when
# the right text is in the prompt. An invented fact is called a hallucination. We cannot read every
# answer ourselves, so we ask another LLM to judge them. This is called "LLM as a judge".
#
# A RAG can fail in two places, and every metric checks one of them. All scores go from 0 to 1:
#
#   RETRIEVAL (finding the text)
#     context precision   Are the useful chunks at the top of the search results?
#     context recall      Did we find all the information we need for the correct answer?
#   GENERATION (writing the answer)
#     faithfulness        Is every claim in the answer supported by the retrieved text?
#     answer relevancy    Does the answer talk about the question?
#
# THE IDEA OF THIS EXERCISE: there is no real RAG here. We wrote the 8 questions, retrieved texts and
# answers by hand, and we put a hallucination into 3 of them on purpose. So we already know what the
# judge should find. First we test the judge. Only then can we trust it with a real RAG.

import os
from typing import cast

from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from pydantic import SecretStr
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.embeddings import BaseRagasEmbeddings, LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    DiscreteMetric,
    Faithfulness,
)
from ragas.metrics.base import Metric
from samples import SAMPLES

OPENROUTER_URL = "https://openrouter.ai/api/v1"
JUDGE_MODEL_NAME = "anthropic/claude-sonnet-5.5"
# Used only for calculating answer relevancy
EMBEDDING_MODEL_NAME = "google/gemini-embedding-2"

# Python counts from 0, so position 3 is sample 4 (Sun Tzu).
SUN_TZU_POSITION = 3


def main() -> None:
    # 1. The judge: the LLM that gives the scores
    # The judge model evaluates our RAG output, and the final LLM output. It uses 4 metrics for this
    judge_model = create_judge_model()

    # 2. The test data: put our list of samples into the form that ragas needs.
    #    SAMPLES is the list in samples.py.
    evaluation_dataset = create_evaluation_dataset(SAMPLES)

    # 3. The four metrics: what the judge should check
    ragas_metrics = create_ragas_metrics(judge_model)

    # 4. Score all samples with the four metrics. Inside, it calls evaluate(),
    #    which is a built in RAGAS function.
    evaluation_result = evaluate_samples(evaluation_dataset, ragas_metrics)

    # 5. The big picture: one average score per metric
    print_average_scores(evaluation_result)

    # 6. More detail: the scores of every sample
    print_scores_per_sample(evaluation_result)

    # 7. Deep dive: look at one bad answer, and ask the judge for its reason
    sun_tzu_sample = SAMPLES[SUN_TZU_POSITION]
    print_sample(sun_tzu_sample)
    new_score = score_faithfulness_again(sun_tzu_sample, judge_model)
    compare_new_and_old_score(new_score, evaluation_result)
    faithfulness_checker = create_faithfulness_checker()
    explain_verdict(sun_tzu_sample, judge_model, faithfulness_checker)


def create_judge_model() -> InstructorBaseRagasLLM:
    print_step_title("1. THE JUDGE: the LLM that gives the scores")
    # The class is called OpenAI, but base_url sends the requests to OpenRouter. There we use a Claude
    # model as the judge.
    openrouter_client = OpenAI(base_url=OPENROUTER_URL, api_key=os.environ["OPENROUTER_API_KEY"])
    # The llm_factory builds the judge, that we use for evaluation
    return llm_factory(JUDGE_MODEL_NAME, client=openrouter_client)


def print_step_title(step_title: str) -> None:
    print("\n" + "=" * 80)
    print(step_title)
    print("=" * 80)


def create_evaluation_dataset(samples: list) -> EvaluationDataset:
    print_step_title("2. TEST DATA: put the samples into a ragas dataset")
    # evaluate() does not accept a normal Python list. It needs an EvaluationDataset.
    evaluation_dataset = EvaluationDataset(samples=samples)
    print(f"The dataset has {len(evaluation_dataset)} samples.")
    return evaluation_dataset


def create_ragas_metrics(judge_model: InstructorBaseRagasLLM) -> list[Metric]:
    print_step_title("3. METRICS: what the judge should check")
    print("Faithfulness, answer relevancy, context precision, context recall")
    return [
        # The judge splits the answer into single claims, and checks each claim against the
        # retrieved text. Score = supported claims / all claims.
        # Example: 4 claims, 1 of them invented = 0.75. So one hallucination does not give 0!
        # This metric does not look at the reference, so it does not know if a claim is true.
        Faithfulness(llm=judge_model),

        # The judge reads only the answer, and guesses which question it belongs to. Then the
        # embedding model compares the guessed question with the real one. Close in meaning = high
        # score. strictness is the number of guesses.
        # This metric does not look at the retrieved text, so it cannot see a hallucination.
        AnswerRelevancy(llm=judge_model, embeddings=create_embedding_model(), strictness=1),

        # The judge checks which retrieved texts were useful for the reference (the correct answer).
        # The score is high when the useful texts come before the useless ones.
        # This metric does not look at the answer: it checks the search, not the chat model.
        ContextPrecision(llm=judge_model),

        # The judge splits the reference into claims, and looks for each one in the retrieved text.
        # A missing claim means: the search did not find everything we needed.
        ContextRecall(llm=judge_model),
    ]


def create_embedding_model() -> BaseRagasEmbeddings:
    # The class is called OpenAIEmbeddings, but OpenRouter gives us a Google model.
    embedding_model = OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url=OPENROUTER_URL,
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        check_embedding_ctx_length=False,  # send plain text. By default, LangChain sends token numbers.
    )
    # This wrapper lets ragas use an embedding model from LangChain.
    return LangchainEmbeddingsWrapper(embedding_model)


# 8 samples x 4 metrics = 32 scores. One score can need more than one request to the judge.
def evaluate_samples(
        evaluation_dataset: EvaluationDataset,
        ragas_metrics: list[Metric]
) -> EvaluationResult:
    print_step_title("4. EVALUATION: score every sample with the four metrics")
    evaluation_result = evaluate(dataset=evaluation_dataset, metrics=ragas_metrics)
    # cast() does nothing when the script runs. It only tells the editor which type we get here,
    # because evaluate() can also return another type, with an option that we don't use.
    return cast(EvaluationResult, evaluation_result)


def print_average_scores(evaluation_result: EvaluationResult) -> None:
    print_step_title("5. AVERAGE SCORES: the big picture")
    print(evaluation_result)


# What to look for:
# - Samples 4 (Sun Tzu), 6 (Confucius) and 8 (Einstein) contain the hallucinations. In our test
#   runs their faithfulness was always below 0.8, between 0.50 and 0.60.
# - Their answer relevancy can still be high. An answer can fit the question and be invented.
# - Samples 1 (Marie Curie) and 2 (Plato) were also below 0.8, and sometimes sample 5
#   (Renaissance artists), although nobody planted a hallucination there. The judge has a point:
#   Plato's answer says "around 387 BC", and this date is not in the retrieved text. So a low
#   score means "read this answer", it does not prove a serious hallucination.
# - The scores change a little from run to run, because the judge is an LLM too.
# - Context precision and recall should be close to 1 everywhere, because we wrote perfect
#   "search results" by hand. These two become interesting with a real search.
def print_scores_per_sample(evaluation_result: EvaluationResult) -> None:
    print_step_title("6. SCORES PER SAMPLE: where is the problem?")
    # An average can hide a bad answer, so always look at the single samples too.
    scores_table = evaluation_result.to_pandas()
    print(scores_table[[
        "user_input",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]].to_string(index=False))


def print_sample(sample) -> None:
    print_step_title("7. DEEP DIVE: why did the Sun Tzu answer get a low score?")
    print(f"Question: {sample.user_input}")
    print(f"Answer:   {sample.response}")
    print(f"Context:  {sample.retrieved_contexts[0]}")


def score_faithfulness_again(sample: SingleTurnSample, judge_model: InstructorBaseRagasLLM) -> float:
    # evaluate() scores all samples with all metrics. single_turn_score() scores one sample with one
    # metric.
    return Faithfulness(llm=judge_model).single_turn_score(sample)


def compare_new_and_old_score(new_score: float, evaluation_result: EvaluationResult) -> None:
    # The two scores can be a little different, because an LLM does not always split the answer into
    # the same claims.
    scores_table = evaluation_result.to_pandas()
    old_score = scores_table.iloc[SUN_TZU_POSITION]["faithfulness"]
    print(f"\nNew faithfulness score:          {new_score:.2f}")
    print(f"Old faithfulness score (step 6): {old_score:.2f}")


# Right now, with Faithfulness we have one score.
# A number does not say what is wrong. With DiscreteMetric we write our own question for the
# judge. "Discrete" means: it must choose one of our allowed values, not a number between 0 and 1.
# A clear yes or no is also easier to use than a score like 0.83. ragas always asks the judge for
# a reason too.
def create_faithfulness_checker() -> DiscreteMetric:
    return DiscreteMetric(
        name="faithfulness_checker",
        allowed_values=["justified", "hallucinated"],
        prompt=(
            "Is the response fully justified by the provided context? "
            "Score 'justified' if the answer only uses information from the context. "
            "Score 'hallucinated' if it includes information not in the context.\n\n"
            "Context: {context}\n"
            "Response: {response}\n\n"
            "Answer with only 'justified' or 'hallucinated'."
        ),
    )


def explain_verdict(
    sample,
    judge_model: InstructorBaseRagasLLM,
    faithfulness_checker: DiscreteMetric
) -> None:
    verdict = faithfulness_checker.score(
        llm=judge_model,
        context=sample.retrieved_contexts[0],
        response=sample.response,
    )
    print(f"\nVerdict: {verdict.value}")
    print(f"Reason:  {verdict.reason}")


main()
