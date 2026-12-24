# RAG from start to end: one question about the movie Terminator 2, one answer.
#
# Run it from the project folder with:  uv run --env-file .env terminator_rag/main.py

import os

from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr

# The text never says "liquid metal robot", it says "T-1000". The search still finds the right chunk,
# because it compares meaning, not words.
QUESTION = "What can the liquid metal robot not turn into?"

MOVIE_TEXT_PATH = "terminator_rag/terminator_2.txt"
DATABASE_FOLDER = "terminator_rag/chroma_db"

EMBEDDING_MODEL_NAME = "openai/text-embedding-3-small"
CHAT_MODEL_NAME = "anthropic/claude-sonnet-5.5"

# The whole text is about 7000 characters, so this gives us about 10 chunks.
CHARACTERS_PER_CHUNK = 850
OVERLAPPING = 150

# How many chunks we retrieve for the question. In books this is called "top k".
CHUNKS_PER_QUESTION = 3


def main():
    # 1. Knowledge base
    movie_documents = load_movie_text()
    chunks = split_into_chunks(movie_documents)
    chroma_db = save_chunks_to_chroma(chunks)

    # 2. The user's query
    question = get_question()

    # 3. Retrieval
    retrieved_chunks = retrieve_chunks(chroma_db, question)

    # 4. Augmentation
    messages = augment_prompt(question, retrieved_chunks)

    # 5. Generation
    chat_model = create_chat_model()
    stream_answer(chat_model, messages)

    # LangSmith traces are sent in the background. Wait for them before the script exits.
    wait_for_all_tracers()


def load_movie_text() -> list[Document]:
    print_step_title("1. KNOWLEDGE BASE: load, split, embed, store")
    # A document loader reads a source and gives back Documents. A Document is LangChain's box for
    # a text plus some information about it (metadata). Here the metadata is the path of the file.
    text_loader = TextLoader(MOVIE_TEXT_PATH, encoding="utf-8")
    # load() always returns a list, because some loaders return many Documents (one per PDF page,
    # for example). TextLoader returns one Document for the whole file.
    movie_documents = text_loader.load()
    print(f"Loaded {len(movie_documents[0].page_content)} characters from {MOVIE_TEXT_PATH}")
    return movie_documents


def print_step_title(step_title: str):
    print("\n" + "=" * 80)
    print(step_title)
    print("=" * 80)


def split_into_chunks(movie_documents: list[Document]) -> list[Document]:
    # The splitter prefers to cut at line breaks. In our file every sentence is on its own line,
    # so no sentence is cut in half.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHARACTERS_PER_CHUNK,
        chunk_overlap=OVERLAPPING,
    )
    chunks = text_splitter.split_documents(movie_documents)
    # Number the chunks, so we can recognise them later in the retrieval step.
    for chunk_number, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_number"] = chunk_number
    print(f"Split the text into {len(chunks)} chunks:")
    print_chunks(chunks)
    return chunks


def print_chunks(chunks: list[Document]):
    for chunk in chunks:
        first_sentence = chunk.page_content.split("\n")[0]
        print(f"  chunk {chunk.metadata['chunk_number']}: {first_sentence} ...")


def save_chunks_to_chroma(chunks: list[Document]) -> Chroma:
    chroma_db = open_chroma_database()
    # Empty the collection first. Without this, every run would add the same chunks again.
    chroma_db.reset_collection()
    # Chroma calls the embedding model here, and stores each chunk together with its vector.
    chroma_db.add_documents(chunks)
    print_first_stored_vector(chroma_db)
    return chroma_db


def open_chroma_database() -> Chroma:
    return Chroma(
        collection_name="terminator_2",  # a collection is like a table in a normal database
        embedding_function=create_embedding_model(),
        persist_directory=DATABASE_FOLDER,
        collection_configuration={"hnsw": {"space": "cosine"}},  # compare vectors by their direction
    )


def create_embedding_model() -> OpenAIEmbeddings:
    # The class is called OpenAIEmbeddings, but base_url sends the requests to OpenRouter.
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        check_embedding_ctx_length=False,  # send plain text. By default, LangChain sends token numbers.
    )


def print_first_stored_vector(chroma_db: Chroma):
    stored_data = chroma_db.get(limit=1, include=["embeddings"])
    first_vector = stored_data["embeddings"][0]
    print(f"Stored every chunk in Chroma as a vector of {len(first_vector)} numbers. One of them starts with:")
    print(f"  {first_vector[0]:.3f}, {first_vector[1]:.3f}, {first_vector[2]:.3f}, ...")


def get_question() -> str:
    print_step_title("2. THE USER'S QUERY")
    print(QUESTION)
    return QUESTION


def retrieve_chunks(chroma_db: Chroma, question: str) -> list[Document]:
    print_step_title("3. RETRIEVAL: find the chunks closest in meaning")
    # A retriever is LangChain's standard search tool: question in, matching Documents out.
    # It turns the question into a vector, and finds the chunks with the closest vectors.
    retriever = chroma_db.as_retriever(search_kwargs={"k": CHUNKS_PER_QUESTION})
    retrieved_chunks = retriever.invoke(question)
    print_chunks(retrieved_chunks)
    return retrieved_chunks


def augment_prompt(question: str, retrieved_chunks: list[Document]) -> list[BaseMessage]:
    print_step_title("4. AUGMENTATION: put the chunks and the question into the prompt")
    # The chat model cannot see our database. It only knows what we write into the prompt,
    # so we put the text of the retrieved chunks next to the question.
    context = ""
    for retrieved_chunk in retrieved_chunks:
        context += retrieved_chunk.page_content + "\n\n"

    prompt_template = create_prompt_template()
    # Fill in the {context} and {question} placeholders. The result is a list of two messages.
    messages = prompt_template.format_messages(context=context, question=question)
    print_messages(messages)
    return messages


def create_prompt_template() -> ChatPromptTemplate:
    # A prompt template is a prompt with empty places in it: {context} and {question}.
    # A chat model receives messages, and every message has a role:
    #   system = our rules for the model, human = what the user says, ai = what the model says.
    return ChatPromptTemplate.from_messages([
        # The model already knows this movie. We forbid it to use that knowledge, so that the
        # answer really comes from our text.
        SystemMessage(
            "Answer the question using only the context. "
            "If the answer is not in the context, say \"I don't know\"."
        ),
        # This becomes a HumanMessage after the placeholders are filled in. A plain HumanMessage
        # does not work here: its text is fixed, so the model would receive the word "{question}".
        HumanMessagePromptTemplate.from_template("Context:\n{context}\nQuestion: {question}"),
    ])


def print_messages(messages: list[BaseMessage]):
    # This is exactly what the chat model receives.
    for message in messages:
        message.pretty_print()


def create_chat_model() -> BaseChatModel:
    # init_chat_model gives us the same kind of object for every provider. To try another model,
    # only CHAT_MODEL_NAME has to change.
    return init_chat_model(CHAT_MODEL_NAME, model_provider="openrouter")


def stream_answer(chat_model: BaseChatModel, messages: list[BaseMessage]):
    print_step_title("5. GENERATION: the chat model writes the answer")
    # invoke() waits for the whole answer. stream() gives us small pieces while the model is still
    # writing, so the user sees the text immediately.
    for answer_piece in chat_model.stream(messages):
        print(answer_piece.text, end="", flush=True)  # flush: show it now, don't collect it first
    print()


main()
