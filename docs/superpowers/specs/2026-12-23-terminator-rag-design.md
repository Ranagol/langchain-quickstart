# Terminator 2 RAG: design

## Why

Andor practised the parts of RAG in separate scripts. This script joins them, from one question to
one answer. It is learning material: it must be easy to read and easy to understand.

## Files

- `terminator_rag/main.py`: the script. Run it from the project folder with
  `uv run --env-file .env terminator_rag/main.py`.
- `terminator_rag/terminator_2.txt`: about 100 sentences about the movie, one sentence per line.
- `terminator_rag/chroma_db/`: created by the script, added to `.gitignore`.

New dependency: `langchain-community`, for `TextLoader`.

## Steps

`main()` calls one helper per step:

1. **Load** the txt file into a LangChain `Document` with `TextLoader`.
2. **Split** it into about 10 chunks with `RecursiveCharacterTextSplitter`. Because every sentence is
   on its own line, chunks end at the end of a sentence, and the overlap repeats whole sentences.
3. **Embed and store** the chunks in Chroma (`openai/text-embedding-3-small`, cosine). The collection
   is emptied at every start, so chunks are not added twice.
4. **Take the user's question** from the `QUESTION` constant at the top of the script.
5. **Retrieve** the 3 closest chunks with `chroma_db.as_retriever()`, and print them.
6. **Augment**: fill the chunks and the question into a `ChatPromptTemplate`. The result is a list
   of messages (system and human).
7. **Generate** the answer with `anthropic/claude-sonnet-5.5` through OpenRouter, and stream it to the
   terminal. The prompt allows only the retrieved chunks as a source; if the answer is not in them,
   the model says it doesn't know.
Every step prints a title and what it produced.

LangSmith traces are flushed before the script exits.

## Code style

One `main()` on top that reads as the list of steps, one helper per step below it, in the order they
are called. Descriptive names, plain loops, short comments.

## Approaches

- **One file in its own directory (chosen by Andor):** one `main()` shows the
  whole path. The file stays short, because the chat parts are gone.
- **One file per step:** each file is tiny, but the reader has to jump between files and imports.
- **Two scripts, build the knowledge base and ask a question:** closest to real projects, but there
  are two `main()` functions, and both need the same embedding and Chroma setup.

Fixed steps instead of an agent: chosen by Andor.

## Left out

Chat, chat history and question rewriting (maybe later), keyword and hybrid search, FAISS, evaluation
scores, charts, comparison of splitting types.

## Done when

- The file is split into about 10 chunks.
- A question about the movie is answered correctly from the text.
- A question the text cannot answer gets "I don't know".
