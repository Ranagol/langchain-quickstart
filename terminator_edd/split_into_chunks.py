# Cuts the long movie text into small pieces (chunks), so the search can find the exact part we need.

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from run_settings import CHARACTERS_PER_CHUNK, OVERLAPPING_CHARACTERS


def split_into_chunks(movie_documents: list[Document]) -> list[Document]:
    # Every sentence is on its own line, and the splitter cuts at line breaks. So sentences stay whole.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHARACTERS_PER_CHUNK,
        chunk_overlap=OVERLAPPING_CHARACTERS,
    )
    chunks = text_splitter.split_documents(movie_documents)
    print(f"SPLIT: {len(chunks)} chunks")
    return chunks
