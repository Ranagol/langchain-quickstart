# Terminator 2 RAG with DeepEval: design

## Why

Andor wants to see a complete, working RAG together with its evaluation, and to find each step easily.
It is learning material: simple, short, and easy to understand. He will run it first, then ask questions.

## Goal

A healthy RAG about Terminator 2, evaluated with single-turn test cases in DeepEval.

## Files

Everything is in the new folder `terminator_deepeval/`. `terminator_rag/` stays exactly as it is.

| File | What happens there |
|------|--------------------|
| `main.py` | Shows all 11 steps in order, with the loop over the questions |
| `load_movie_text.py` | Reads the movie text |
| `split_into_chunks.py` | Cuts the text into chunks |
| `store_in_chroma.py` | Turns the chunks into vectors and stores them in ChromaDB |
| `retrieve_chunks.py` | Finds the 3 chunks closest to a question |
| `augment_prompt.py` | Puts the chunks and the question into one prompt |
| `generate_answer.py` | The chat model writes the answer |
| `goldens.py` | 6 questions with correct answers, written by hand |
| `create_test_case.py` | Prints one answer, and saves it as an `LLMTestCase` |
| `evaluate_answers.py` | The judge scores every test case with four metrics |
| `openrouter_costs.py` | Shows the money left on the OpenRouter key before and after the run, and the cost |
| `terminator_2.txt` | A copy of the movie text |
| `chroma_db/` | Created by the app, added to `.gitignore` |

Run it from the project folder:
`uv run --env-file .env terminator_deepeval/main.py`

The file names have no step numbers (decided by Andor). `main.py` shows the order.

## Goldens

1. What can the T-1000 not turn into?
2. How does Sarah open the lock of her room in the hospital?
3. What is the real name of the dog?
4. How is the T-1000 destroyed?
5. Who is the real father of John Connor?
6. Who composed the music of the movie? (not in the text, so the correct answer is "I don't know")

## Models and settings

- Everything goes through OpenRouter. No OpenAI models.
- Chat model and judge: `anthropic/claude-sonnet-5.5`. Embeddings: `google/gemini-embedding-2`.
- Chunk size 850, overlap 150, 3 chunks per question, as in `terminator_rag`.
- Metrics: contextual precision, contextual recall, faithfulness, answer relevancy. Threshold 0.8.
- Faithfulness uses `penalize_ambiguous_claims=True`, so claims that the chunks don't support lower the score.

Each setting is a named constant at the top of the file that uses it, so it is easy to change later.

## Approaches

- **One file per step, and `evaluate()` in a normal script (chosen):** Andor asked for separate files,
  and `evaluate()` is what he already used in `andor.py`.
- **One file per step, and pytest with `deepeval test run`:** closer to a real project with automatic
  checks, but it adds pytest as a second new topic.
- **One file for everything:** easy to read from top to bottom, but Andor wants to avoid it here.

## Code style

Short functions with descriptive names and return types, plain loops, short comments, main function
first in every file. Steps print what they produced; `main()` does not print. `main()` waits for the
LangSmith traces before it exits.

## Left out

Breaking the RAG on purpose (the next exercise), generated goldens, pytest, chat history, Confident AI,
and the contextual relevancy metric. That metric gives low scores when chunks contain extra sentences,
and ours do, so it would make a healthy RAG look bad.

## Done when

- One command runs all steps, and questions 1 to 5 get a correct answer from the text. Question 6 gets
  "I don't know".
- DeepEval prints four scores for every question. Scores below 0.8 are reported and explained, not hidden.
- Pyright shows 0 errors.
- `terminator_rag/` is unchanged.
