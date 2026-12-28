# The G in RAG: the chat model reads the prompt and writes the answer (generation).

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from run_settings import CHAT_MODEL_NAME

chat_model = init_chat_model(CHAT_MODEL_NAME, model_provider="openrouter")


def generate_answer(messages: list[BaseMessage]) -> str:
    return chat_model.invoke(messages).text
