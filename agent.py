from langchain.agents import create_agent
from langchain_core.tracers.langchain import wait_for_all_tracers


# This is an ordinary Python function. It returns dummy data. This will be the tool.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

# This is a simple Langchain agent. Just Python code. Not AI.
agent = create_agent(
    # This LLM can produce only text. Can't do any action, can't do any lookup.
    model="openrouter:openai/gpt-4o-mini",
    # An agent can tell the LLM: hey, run this tool for me. Langchain will in the background
    # send a full description of get_weather() function to LLM, with our request.
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

# Our question for the LLM is sent here.
result = agent.invoke(
    {"messages": [
        {"role": "user", "content": "What's the weather in San Francisco?"}
    ]}
)

# Run this app with this command: uv run --env-file .env agent.py
# Here we just print out the end result.
for message in result["messages"]:
    message.pretty_print()

# LangSmith tracing is switched on by the LANGSMITH_* settings in .env; no other code is needed.
# Traces are sent in the background, so wait for them to finish before the script exits.
wait_for_all_tracers()

"""
================================ Human Message =================================

What's the weather in San Francisco?
================================== Ai Message ==================================
Tool Calls:
  get_weather (call_KwwGo16h6YqyMQWVqNXv4pFG)
 Call ID: call_KwwGo16h6YqyMQWVqNXv4pFG
  Args:
    city: San Francisco
================================= Tool Message =================================
Name: get_weather

It's always sunny in San Francisco!
================================== Ai Message ==================================

The weather in San Francisco is always sunny!
"""

