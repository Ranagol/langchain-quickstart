# Evaluation-driven development (EDD) with our RAG about the movie Terminator 2.
#
# One EDD round:
#   A. Run this file. The first run saves the scores of the unchanged RAG: this is our baseline.
#   B. Find the lowest score that is a real problem, and read the judge's reason.
#   C. Change ONE thing in the RAG, for example CHUNKS_PER_QUESTION in run_settings.py.
#   D. Run this file again.
#   E. Read the comparison. Better: keep the change. Worse: undo it.
#
# Compared with terminator_single_turn, steps 12 and 13 are new. In step 10, the correctness metric is new.
#
# Run it from the project folder with:  uv run --env-file .env terminator_edd/main.py
#
# main() shows all 14 steps. To see the details of a step, open the file that its function comes from.

from datetime import datetime

from augment_prompt import augment_prompt
from compare_with_baseline import compare_with_baseline
from create_test_case import create_test_case, print_question_and_answer
from deepeval import evaluate
from deepeval.evaluate import DisplayConfig
from evaluation_metrics import create_metrics
from generate_answer import generate_answer
from goldens import GOLDENS
from langchain_core.tracers.langchain import wait_for_all_tracers
from load_movie_text import load_movie_text
from openrouter_costs import get_money_left, get_money_left_after_run, print_costs
from retrieve_chunks import retrieve_chunks
from run_settings import RUN_SETTINGS
from save_scores import save_scores
from split_into_chunks import split_into_chunks
from store_in_chroma import store_in_chroma

# The name of this run is the date and time when it started, for example 2026-12-28_14:35
RUN_NAME = datetime.now().strftime("%Y-%m-%d_%H:%M")


def main() -> None:
    # 1. Check the money: how much is left on our OpenRouter key?
    money_before = get_money_left()

    # ---------- PREPARE THE RAG ----------

    # 2. Load: read the movie text
    movie_documents = load_movie_text()

    # 3. Split: cut the text into chunks
    chunks = split_into_chunks(movie_documents)

    # 4. Embed and store: turn the chunks into vectors, and save them in ChromaDB
    chroma_db = store_in_chroma(chunks)

    # ---------- USE THE RAG, once for every question ----------

    test_cases = []
    for golden in GOLDENS:

        # 5. Take a question from our list
        question = golden.input

        # 6. Retrieve: find the chunks closest in meaning to the question
        retrieved_chunks = retrieve_chunks(chroma_db, question)

        # 7. Augment: put the chunks and the question into one prompt
        messages = augment_prompt(question, retrieved_chunks)

        # 8. Generate: the chat model writes the answer
        answer = generate_answer(messages)

        # 9. Display the answer, and save everything for the evaluation
        print_question_and_answer(question, answer)
        # We create from the goldens, llm answers, chunks test cases, that will be evaluated by Deepeval
        test_case = create_test_case(golden, answer, retrieved_chunks)
        test_cases.append(test_case)

    # ---------- EVALUATE THE RAG ---------- 

    # 10. Create the metrics: what do we want to measure?
    metrics = create_metrics()

    # 11. Score: a judge model scores every test case with five metrics.
    # 5 test cases x 5 metrics = 25 scores. DeepEval prints them, with the reason for each score.
    evaluation_result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        # By default, DeepEval hides the details of passed tests. We want to see them.
        display_config=DisplayConfig(truncate_passing_cases=False),
    )

    # ---------- EVALUATION-DRIVEN DEVELOPMENT ----------

    # 12. Save the settings, answers and scores of this run
    save_scores(evaluation_result, RUN_SETTINGS, RUN_NAME)

    # 13. Compare: did our change make the RAG better or worse than the baseline?
    compare_with_baseline(RUN_NAME)

    # 14. Check the money again, and show what this run cost
    money_after = get_money_left_after_run()
    print_costs(money_before, money_after)

    # Not a step of the RAG: LangSmith traces are sent in the background, so wait for them.
    # wait_for_all_tracers()


main()
