# Reads the movie text from the file.

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

MOVIE_TEXT_PATH = "terminator_single_turn/terminator_2.txt"


def load_movie_text() -> list[Document]:
    text_loader = TextLoader(MOVIE_TEXT_PATH, encoding="utf-8")
    # A list with one Document, because we have one file. A Document is a text plus its metadata.
    movie_documents = text_loader.load()
    print(f"LOAD: {len(movie_documents[0].page_content)} characters from {MOVIE_TEXT_PATH}")
    return movie_documents
