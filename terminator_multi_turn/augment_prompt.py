# The A in RAG: puts the retrieved chunks, the chat history and the question into one prompt
# (augmentation).

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# The model already knows this movie. The system message forbids it to use that knowledge, so the
# answer really comes from our text, from our RAG.
prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "Answer the question using only the context. Answer in one or two short sentences. "
            "Use the earlier messages to understand what the question is about. "
            "If the answer is not in the context, say \"I don't know\"."
        ),
    ),
    # The earlier questions and answers of this conversation go here. An LLM remembers nothing between
    # two calls, so we must send them again every time. For the first question, the list is empty.
    MessagesPlaceholder("chat_history"),
    ("human", "Context:\n{context}\nQuestion: {question}"),
])


def augment_prompt(
        question: str,
        retrieved_chunks: list[Document],
        chat_history: list[BaseMessage]
) -> list[BaseMessage]:

    context = merge_chunks_into_one_text(retrieved_chunks)

    # The result is a list: the system message, the earlier messages, and the new question.
    return prompt_template.format_messages(
        context=context,
        chat_history=chat_history,
        question=question,
    )


# The prompt needs one long text, not a list of Documents. An empty line separates the chunks.
def merge_chunks_into_one_text(retrieved_chunks: list[Document]) -> str:
    context = ""
    for retrieved_chunk in retrieved_chunks:
        context += retrieved_chunk.page_content + "\n\n"
    return context
