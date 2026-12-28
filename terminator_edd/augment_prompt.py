# The A in RAG: puts the retrieved chunks and the question into one prompt (augmentation).

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from run_settings import HUMAN_MESSAGE, SYSTEM_MESSAGE

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_MESSAGE),
    ("human", HUMAN_MESSAGE),
])


def augment_prompt(
        question: str,
        retrieved_chunks: list[Document]
) -> list[BaseMessage]:

    context = merge_chunks_into_one_text(retrieved_chunks)
    
    # Fill in the {context} and {question} placeholders. The result is a list of two messages.
    return prompt_template.format_messages(context=context, question=question)


# The prompt needs one long text, not a list of Documents. An empty line separates the chunks.
def merge_chunks_into_one_text(retrieved_chunks: list[Document]) -> str:
    context = ""
    for retrieved_chunk in retrieved_chunks:
        context += retrieved_chunk.page_content + "\n\n"
    return context
