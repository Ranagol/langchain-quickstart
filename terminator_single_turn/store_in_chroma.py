# Turns every chunk into a vector (a list of numbers for its meaning), and stores both in ChromaDB.

import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

DATABASE_FOLDER = "terminator_single_turn/chroma_db"
EMBEDDING_MODEL_NAME = "google/gemini-embedding-2"


def store_in_chroma(chunks: list[Document]) -> Chroma:

    chroma_db = open_chroma_database()

    # Empty the collection first. Without this, every new run would add the same chunks again.
    chroma_db.reset_collection()
    # Chroma calls the embedding model here.
    chroma_db.add_documents(chunks)
    print(f"STORE: {len(chunks)} chunks saved in {DATABASE_FOLDER}")
    return chroma_db


def open_chroma_database() -> Chroma:
    return Chroma(
        collection_name="terminator_2",  # a collection is like a table in a normal database
        embedding_function=create_embedding_model(),
        persist_directory=DATABASE_FOLDER,
        collection_configuration={"hnsw": {"space": "cosine"}},  # compare vectors by their direction
    )


def create_embedding_model() -> OpenAIEmbeddings:
    # The class is called OpenAIEmbeddings, but OpenRouter gives us a Google model.
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        check_embedding_ctx_length=False,  # send plain text. By default, LangChain sends token numbers.
    )
