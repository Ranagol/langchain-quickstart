# The LLM judge: is the agent's final answer good?
#
# The quality of an answer has no clear right answer, so we can't check it with ==. We ask another LLM.
# The judge does not check the tool or the parameters. The code in check_tool_call.py does that.
#
# A judge can be wrong too. Read some of its reasons yourself before you trust the score.

from typing import cast

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

JUDGE_PROMPT = """
You evaluate the answer of a career consultant agent.

Question of the user:
{question}

Data that the agent got from its tools:
{tool_data}

Answer of the agent:
{answer}

The answer is good if all of these are true:
- It answers the question, or helps the user with the next step.
- It does not contradict the data from the tools.
- It does not present invented salaries or job offers as real data.

Do not judge whether the agent used the right tool.
"""


# The form that the judge has to fill in. The reason comes first, so the judge thinks before it decides.
class Verdict(BaseModel):
    reason: str
    is_good: bool


def judge_answer(
        judge_model: ChatOpenAI,
        question: str,
        messages: list[BaseMessage]
) -> Verdict:
    prompt = JUDGE_PROMPT.format(
        question=question,
        tool_data=get_tool_data(messages),
        answer=messages[-1].text,  # the last message is the final answer
    )
    # with_structured_output() makes sure that we get a Verdict back, and not free text.
    verdict = judge_model.with_structured_output(Verdict).invoke(prompt)
    # cast() does nothing when the script runs. It only tells the editor which type we get here.
    return cast(Verdict, verdict)


# What the tools returned to the agent. The judge needs it to notice wrong or invented numbers.
def get_tool_data(messages: list[BaseMessage]) -> str:
    tool_data = ""
    for message in messages:
        if isinstance(message, ToolMessage):
            tool_data += f"{message.name}: {message.text}\n"
    return tool_data or "The agent did not use a tool."
