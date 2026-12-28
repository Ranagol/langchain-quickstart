# The bridge between the RAG and DeepEval: shows one answer, and saves it as a test case.
#
# Golden    = question + correct answer. We know this before the RAG runs.
# Test case = golden + the real answer + the retrieved chunks. We know this only after the RAG runs.
#
# "Single turn" means: one question and one answer, without a chat history.

from deepeval.dataset import Golden
from deepeval.test_case import LLMTestCase
from langchain_core.documents import Document


def print_question_and_answer(
        question: str,
        answer: str
) -> None:
    print(f"\nQUESTION: {question}\nANSWER:   {answer}")


def create_test_case(
        golden: Golden, 
        answer: str, 
        retrieved_chunks: list[Document]
) -> LLMTestCase:
    return LLMTestCase(
        input=golden.input,
        expected_output=golden.expected_output,
        actual_output=answer,
        retrieval_context=extract_only_text_from_chunk(retrieved_chunks),
    )


# Chunks in this momenet are in a LangChaing Document class. DeepEval does not know LangChain Documents. 
# It needs the plain texts. We must extract the plain texts from every Document class.
def extract_only_text_from_chunk(retrieved_chunks: list[Document]) -> list:
    chunk_texts = []
    for retrieved_chunk in retrieved_chunks:
        chunk_texts.append(retrieved_chunk.page_content)
    return chunk_texts
