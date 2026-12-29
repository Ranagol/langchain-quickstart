import os

from langchain.agents import create_agent
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr


# Define tools - same pattern as before!
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # In production, this would call a real weather API
    return f"The weather in {city} is sunny, 72°F"

@tool
def calculator_multiply(num1: float, num2: float) -> float:
    """Multiply two numbers."""
    return num1 * num2

# Create model (API key from environment)
model = ChatOpenAI(
    model="openai/gpt-6-luna",
    base_url="https://openrouter.ai/api/v1",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
)

# Create checkpointer for memory
checkpointer = InMemorySaver()

# Create agent - this handles all the tool calling logic!
agent = create_agent(
    model=model,
    tools=[get_weather, calculator_multiply],
    system_prompt="You are a helpful assistant that can check weather and do calculations.",
    checkpointer=checkpointer,
)

# Use the agent with thread-based memory
config: RunnableConfig = {"configurable": {"thread_id": "conversation-1"}}

# First message from the user
response = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in Paris?"}]},
    config=config
)
print(response["messages"][-1].content)

# Continue the conversation - the agent remembers context
response = agent.invoke(
    {"messages": [{"role": "user", "content": "Now calculate 25 * 4"}]},
    config=config
)
print(response["messages"][-1].content)

# We create a different thread - a fresh conversation
config2: RunnableConfig = {"configurable": {"thread_id": "conversation-2"}}
response = agent.invoke(
    {"messages": [{"role": "user", "content": "Hello!"}]},
    config2
)
print(response["messages"][-1].content)


