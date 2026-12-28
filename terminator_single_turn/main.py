# A RAG about the movie Terminator 2, and an evaluation of its answers with DeepEval.
#
# Run it from the project folder with:  uv run --env-file .env terminator_single_turn/main.py
#
# main() shows all 11 steps. To see the details of a step, open the file that its function comes from.

from augment_prompt import augment_prompt
from create_test_case import create_test_case, print_question_and_answer
from deepeval import evaluate
from deepeval.evaluate import DisplayConfig
from evaluation_metrics import metrics
from generate_answer import generate_answer
from goldens import GOLDENS
from langchain_core.tracers.langchain import wait_for_all_tracers
from load_movie_text import load_movie_text
from openrouter_costs import get_money_left, get_money_left_after_run, print_costs
from retrieve_chunks import retrieve_chunks
from split_into_chunks import split_into_chunks
from store_in_chroma import store_in_chroma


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

    # ---------- EVALUATE THE RAG ---------- I STOPPED HERE!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    # 10. Score: a judge model scores every test case with four metrics.
    # 6 test cases x 4 metrics = 24 scores. DeepEval prints them, with the reason for each score.
    evaluate(
        test_cases=test_cases,
        metrics=metrics,
        # By default, DeepEval hides the details of passed tests. We want to see them.
        display_config=DisplayConfig(truncate_passing_cases=False),
    )

    # 11. Check the money again, and show what this run cost
    money_after = get_money_left_after_run()
    print_costs(money_before, money_after)

    # Not a step of the RAG: LangSmith traces are sent in the background, so wait for them.
    # wait_for_all_tracers()


main()
