# Exercise: Search inside a PDF, using LangChain and a Chroma database.
#
# Run it with:  uv run --env-file .env chromadb_practice.py
#
# The steps:
#   1. Load the text of the PDF (from the RAG folder) into a Python variable.
#   2. Split the text into small chunks.
#   3. Turn every chunk into an embedding (a vector) and save it into a Chroma database.
#   4. Search the database.

import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from pypdf import PdfReader

# A guest guide of an invented hotel: 3 pages, 4 short topics on each page.
PDF_PATH = "RAG/hotel_guide.pdf"

DATABASE_FOLDER = "RAG/chroma_db"

# The same OpenAI model as in rag.py. We reach it through OpenRouter.
EMBEDDING_MODEL_NAME = "openai/text-embedding-3-small"

# Small chunks give precise search results: each vector describes one idea, not a whole page.
# Every topic in our PDF is shorter than 100 characters, so one topic becomes one chunk.
CHARACTERS_PER_CHUNK = 100

# Neighbouring chunks share up to this many characters, so an idea at the border is not cut in half.
# In this PDF nothing is repeated, because every chunk already ends where a topic ends.
OVERLAPPING = 20

RESULTS_PER_QUERY = 3


def main():
    pdf_pages = load_pdf_pages()
    chunks = split_pages_into_chunks(pdf_pages)
    embedding_model = create_embedding_model()
    chroma_db = create_or_open_chroma_database(embedding_model)

    # Empty the collection first. Without this, every run would add the same chunks again.
    chroma_db.reset_collection()
    save_chunks_to_db(chroma_db, chunks)

    # The questions use different words than the PDF. The search still finds the answers, because it
    # compares meaning. For example, the PDF never says "puppy" or "internet".
    search_db(chroma_db, "Can I bring my puppy?")
    search_db(chroma_db, "How do I connect to the internet?")
    search_db(chroma_db, "Where can I swim?")

# We transform here the 3 pdf pages to 3 Langchain Documents, with some metadata. These are not
# chunks yet.
def load_pdf_pages() -> list[Document]:
    pdf_reader = PdfReader(PDF_PATH)
    pdf_pages = []
    for page_number, pdf_page in enumerate(pdf_reader.pages, start=1):
        page_text = pdf_page.extract_text()
        # A Document is LangChain's box for a text plus some information about it (metadata).
        # The text splitter copies the metadata to every chunk, so later we know the page of each chunk.
        page_document = Document(
            page_content=page_text,
            metadata={"source": PDF_PATH, "page": page_number},
        )
        pdf_pages.append(page_document)
    print(f"Loaded {len(pdf_pages)} pages from {PDF_PATH}")
    return pdf_pages

# 3 pages become 12 smaller chunks: 4 chunks from every page.
def split_pages_into_chunks(pdf_pages: list[Document]) -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHARACTERS_PER_CHUNK,
        chunk_overlap=OVERLAPPING,
    )
    # We give all 3 pdf pages to the text splitter
    chunks = text_splitter.split_documents(pdf_pages)
    print(f"Split the pages into {len(chunks)} chunks")
    return chunks

def create_embedding_model() -> OpenAIEmbeddings:
    # The class is called OpenAIEmbeddings, but base_url sends the requests to OpenRouter instead of OpenAI.
    # OpenRouter understands the same request format.
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),  # SecretStr hides the key if it gets printed
        check_embedding_ctx_length=False,  # send plain text. By default, LangChain sends token numbers.
    )

# If the database already exists in the folder, Chroma opens it instead of creating a new one.
def create_or_open_chroma_database(embedding_model: OpenAIEmbeddings) -> Chroma:
    
    return Chroma(
        collection_name="hotel_guide",  # a collection is like a table in a normal database
        embedding_function=embedding_model,
        persist_directory=DATABASE_FOLDER,  # save chroma db to laptop, not only in memory
        collection_configuration={"hnsw": {"space": "cosine"}},  # compare vectors by their direction
    )

def save_chunks_to_db(chroma_db: Chroma, chunks: list[Document]):

    # Chroma calls the embedding model for us here: it stores each text together with its vector.
    chroma_db.add_documents(chunks)
    print(f"Saved {len(chunks)} embeddings to {DATABASE_FOLDER}")


def search_db(chroma_db: Chroma, question: str):
    # Chroma turns the question into a vector too, then finds the chunks with the closest vectors.
    search_results = chroma_db.similarity_search_with_score(question, k=RESULTS_PER_QUERY)

    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)
    for found_chunk, distance in search_results:
        # This is a distance, not a similarity: a SMALLER number means a better match.
        print(f"\n[page {found_chunk.metadata['page']}, distance {distance:.2f}]")
        print(found_chunk.page_content)


main()


