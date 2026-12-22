import urllib.error
import urllib.request

from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver


# A Python function that downloads a web page and returns its text. Here it downloads the whole book 
# from Project Gutenberg, about 300 KB of text. The @tool line marks it as a tool the LLM can ask for
# This will be needed, because a user will have a question about the book "The Great Gatsby"
@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL.
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"
    text = raw.decode("utf-8", errors="replace")
    return text


# We instruct here the LLM to use our tool, the fetch_text_from_url
SYSTEM_PROMPT = """
You are a literary data assistant.

## Capabilities

- `fetch_text_from_url`: loads document text from a URL into the conversation.
Do not guess line counts or positions—ground them in tool results from the saved file.
"""

# Claude Sonnet 4.6 is blocked by our OpenRouter guardrail, so we use gpt-4o-mini (same as agent.py).
model = init_chat_model(
    "openrouter:openai/gpt-6-luna",
    temperature=0.5,   # supported by gpt-4o-mini
    timeout=300_000,   # in MILLISECONDS for OpenRouter: 300_000 ms = 5 minutes to wait for a reply
    max_tokens=16384,  # gpt-4o-mini can write at most 16,384 tokens per reply
)

# The memory, InMemorySaver() and thread_id gives the agents memory of a conversation. Each thread_id 
# (great-gatsby-lc, great-gatsby-da) is a separate conversation, so the two agents don't see each 
# other's messages.
checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

deep_agent = create_deep_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

content = """
Project Gutenberg hosts a full plain-text copy of F. Scott Fitzgerald's The Great Gatsby.
URL: https://www.gutenberg.org/files/64317/64317-0.txt

Answer as much as you can:

1) How many lines in the complete Gutenberg file contain the substring `Gatsby` (count lines, not occurrences within a line, each line ends with a line break).
2) The 1-based line number of the first line in the file that contains `Daisy`.
3) A two-sentence neutral synopsis.

Do your best on (1) and (2). If at any point you realize you cannot **verify** an exact answer with
your available tools and reasoning, do not fabricate numbers: use `null` for that field and spell out
the limitation in `how_you_computed_counts`. If you encounter any errors please report what the error was and what the error message was.
"""

# This method will run both agents, and display in terminal what is happening
def run(name, agent_to_run, thread_id):
    """Run one agent. If it fails, return the error as its result instead of stopping the script,
    so the other agent still gets its turn. (Example: the normal agent can put the whole book into
    the conversation several times and go over the model's 128,000-token limit.)"""
    print(f"Running {name}...", flush=True)
    try:
        result = agent_to_run.invoke(
            {"messages": [{"role": "user", "content": content}]},
            # Each thread_id (great-gatsby-lc, great-gatsby-da) is a separate conversation, so the
            # two agents don't see each other's messages.
            config={"configurable": {"thread_id": thread_id}},
        )
        # .text keeps only the answer text and drops the model's internal "reasoning" notes.
        # The model writes Markdown; remove the ** bold markers, which look odd in a terminal.
        return result["messages"][-1].text.replace("**", "")
    except Exception as e:  # noqa: BLE001 -- on purpose: any failure becomes this agent's result so the other agent still runs
        return f"FAILED with {type(e).__name__}: {e}"


agent_answer = run("create_agent", agent, "great-gatsby-lc")
deep_agent_answer = run("create_deep_agent", deep_agent, "great-gatsby-da")

for title, answer in [
    ("Normal agent (create_agent)", agent_answer),
    ("Deep agent (create_deep_agent)", deep_agent_answer),
]:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}\n{answer}")

# LangSmith tracing is switched on by the LANGSMITH_* settings in .env; no other code is needed.
# Traces are sent in the background, so wait for them to finish before the script exits.
wait_for_all_tracers()

# Run this script: uv run --env-file .env research_agent.py

"""
Running create_agent...
Running create_deep_agent...

======================================================================
Normal agent (create_agent)
======================================================================
1. Lines containing `Gatsby`: null
2. First line containing `Daisy` (1-based): null
3. Nick Carraway recounts the summer he becomes entangled in the lives of his wealthy neighbors, especially the mysterious Jay Gatsby and Gatsby’s former love, Daisy Buchanan. Gatsby’s effort to revive their past ends in tragedy, exposing the carelessness and social divisions surrounding them.

how_you_computed_counts: I fetched the Gutenberg text successfully, but the available result provides no line numbers or counting facility. I therefore can’t verify either exact line count or the first matching line number, and have left both as `null` rather than estimate them.

Errors: None encountered.

======================================================================
Deep agent (create_deep_agent)
======================================================================
1. Lines containing `Gatsby`: 258
2. First line containing `Daisy`: 181
3. Synopsis: Nick Carraway moves to Long Island and becomes drawn into the lives of his wealthy neighbor Jay Gatsby and the Buchanans. Gatsby’s longing for Daisy leads to a reunion and a series of events that expose the costs of his hopes and the carelessness of the privileged people around him.

how_you_computed_counts: I counted literal, case-sensitive `Gatsby` matches by line in the retrieved 6,407-line Gutenberg file and used the reported line number of the first `Daisy` match. The fetch result was too large to display inline, so it was saved as a file and checked there; no errors occurred.
"""