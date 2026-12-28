# The R in RAG: finds the chunks that are closest in meaning to the question.

from langchain_chroma import Chroma
from langchain_core.documents import Document

# In books this is called "top k".
CHUNKS_PER_QUESTION = 3


def retrieve_chunks(
        chroma_db: Chroma,
        question: str
) -> list[Document]:
    # Chroma turns the question into a vector too, and returns the chunks with the closest vectors.
    # The closest chunk comes first.
    return chroma_db.similarity_search(question, k=CHUNKS_PER_QUESTION)
