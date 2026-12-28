# Saves every question and answer twice, because two different readers need them:
#
# chat_history = LangChain messages. The chat model reads them, to remember the conversation.
# turns        = DeepEval turns. The judge reads them later, to score the conversation.
#
# A turn is one message: either a question of the user, or an answer of the assistant (our RAG).

from deepeval.test_case import Turn
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


# Only the question and the answer, without the chunks. So the prompt stays short. Chat history is
# for the conversation with the LLM.
def add_to_chat_history(
        chat_history: list[BaseMessage],
        question: str,
        answer: str
) -> None:
    # A Python list keeps the insertion order. And the insertion order is according how the chat happened.+
    chat_history.append(HumanMessage(question))
    chat_history.append(AIMessage(answer))

# Turns will be used for Deepeval evaluation
def add_to_turns(
        turns: list[Turn],
        question: str,
        answer: str,
        retrieved_chunks: list[Document]
) -> None:
    user_turn = Turn(role="user", content=question)
    turns.append(user_turn)

    # The chunks belong to the answer, because the RAG used them to write it.
    assistant_turn = Turn(
        role="assistant",
        content=answer,
        retrieval_context=extract_only_text_from_chunks(retrieved_chunks),
    )
    turns.append(assistant_turn)


# DeepEval does not know LangChain Documents. It needs the plain texts.
def extract_only_text_from_chunks(retrieved_chunks: list[Document]) -> list:
    chunk_texts = []
    for retrieved_chunk in retrieved_chunks:
        chunk_texts.append(retrieved_chunk.page_content)
    return chunk_texts
