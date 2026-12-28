# The A in RAG: puts the retrieved chunks and the question into one prompt (augmentation).

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

# The model already knows this movie. The system message forbids it to use that knowledge, so the
# answer really comes from our text, from our RAG.
SYSTEM_MESSAGE = (
    "Answer the question using only the context. Answer in one or two short sentences. "
    "If the answer is not in the context, say \"I don't know\"."
)

# Yes, the selected chunks are sent to the llm inside the HumanMessage
HUMAN_MESSAGE = "Context:\n{context}\nQuestion: {question}"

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
