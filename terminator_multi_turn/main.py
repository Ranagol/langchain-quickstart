# A RAG chat about the movie Terminator 2, and a multi-turn evaluation of it with DeepEval.
#
# Multi-turn means: the user asks several questions in one conversation, and the RAG must remember
# what was said before. The project terminator_single_turn does the same with single questions.
#
# Run it from the project folder with:
#     uv run --env-file .env terminator_multi_turn/main.py
#
# main() shows all 11 steps. To see the details of a step, open the file that its function comes from.

from augment_prompt import augment_prompt
from deepeval import evaluate
from deepeval.evaluate import DisplayConfig
from deepeval.test_case import ConversationalTestCase
from evaluation_metrics import metrics
from generate_answer import generate_answer
from goldens import GOLDENS

# from langchain_core.tracers.langchain import wait_for_all_tracers
from load_movie_text import load_movie_text
from openrouter_costs import get_money_left, get_money_left_after_run, print_costs
from print_conversation import print_conversation_title, print_question_and_answer
from retrieve_chunks import retrieve_chunks
from save_messages import add_to_chat_history, add_to_turns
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

    # ---------- USE THE RAG, once for every question of every conversation ----------

    test_cases = []

    for golden in GOLDENS:
        print_conversation_title(golden.scenario)

        # Every conversation starts empty: the RAG must not remember the conversation before it.
        chat_history = []  # for the chat model
        turns = []  # for DeepEval

        # "or []" is only for the type checker, to avoud the red wiggly underscore.
        for user_turn in golden.turns or []:
            # The user_turn is a Turn object, that's content contains the user's question.
            question = user_turn.content

            # 5. Retrieve: find the chunks closest in meaning to the question.
            # The search does not see the chat history. For "How is it destroyed?", it does not know
            # what "it" is, so it can find the wrong chunks. The evaluation should show us this.
            retrieved_chunks = retrieve_chunks(chroma_db, question)

            # 6. Augment: put the chunks, the chat history and the question into one prompt
            messages = augment_prompt(question, retrieved_chunks, chat_history)

            # 7. Generate: the chat model writes the answer. 
            answer = generate_answer(messages) # The answer variable does not contain the RAG chunks!
            print_question_and_answer(question, answer)

            # 8. Remember: save the question and the answer, for the next question and for DeepEval
            add_to_chat_history(chat_history, question, answer)  # for the chat model
            add_to_turns(turns, question, answer, retrieved_chunks) # for DeepEval

        # 9. The conversation is over: the whole conversation becomes one test case
        test_case = ConversationalTestCase(turns=turns, expected_outcome=golden.expected_outcome)
        # We have two chat conversations. Every chat conversation will be added to test_cases
        test_cases.append(test_case)

    # ---------- EVALUATE THE RAG ----------

    # 10. Score: a judge model scores every conversation with four metrics.
    # 2 conversations x 4 metrics = 8 scores. DeepEval prints them, with the reason for each score.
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
