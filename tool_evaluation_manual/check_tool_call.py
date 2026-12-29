# The deterministic check: compares the agent's tool calls with what we expected, using plain code.
#
# It is fast and free. "Deterministic" means: same input, always the same result.
#
# THREE LEVELS OF CORRECTNESS
#   1. Tool selection         Did the agent pick the right tool?   -> checked here
#   2. Parameter extraction   Did it pass the right parameters?    -> checked here
#   3. Answer quality         Is the final answer good?            -> see judge_answer.py
#
# THE RULE
#   We expect a tool:   the agent must call it, and pass the right parameters.
#   We expect no tool:  the agent must not call any tool, so it passes no parameters either.

from langchain_core.messages import AIMessage, BaseMessage, ToolCall


# The messages are the whole conversation: our question, the tool calls, the tool results and the final
# answer.
# Returns an empty list if the agent answered without a tool.
def get_tool_calls(messages: list[BaseMessage]) -> list[ToolCall]:
    tool_calls = []
    for message in messages:
        if isinstance(message, AIMessage):
            #  The tool calls are inside the AI messages.
            tool_calls.extend(message.tool_calls)
    return tool_calls


# Level 1: tool selection. The agent may call other tools too, if the expected tool is one of them.
def check_tool_correctness(
        expected_tool: str | None,
        tool_calls: list[ToolCall]
) -> bool:
    if expected_tool is None:
        return len(tool_calls) == 0

    for tool_call in tool_calls:
        if tool_call["name"] == expected_tool:
            return True
    return False


# Level 2: parameters. Returns None if we can't check them: we expect a tool, but the question does not say
# which parameters are right.
def check_params_correctness(
        test_case: dict,
        tool_calls: list[ToolCall]
) -> bool | None:
    if test_case["expected_tool"] is None:
        return len(tool_calls) == 0

    if test_case["expected_params"] is None:
        return None

    # The agent can call the same tool several times, for example for Berlin and for London. It is enough if
    # one of these calls has the parameters that we expect.
    for tool_call in tool_calls:
        if tool_call["name"] == test_case["expected_tool"]:
            if has_expected_params(tool_call["args"], test_case["expected_params"]):
                return True
    return False


# The expected text must be somewhere in the parameter. Upper and lower case do not matter. So for
# "data scientist", all of these are right: "Data Scientist", "data scientists", "Senior data scientist".
def has_expected_params(
        actual_params: dict,
        expected_params: dict
) -> bool:
    for param_name, expected_value in expected_params.items():
        actual_value = str(actual_params.get(param_name, ""))
        if expected_value.lower() not in actual_value.lower():
            return False
    return True
