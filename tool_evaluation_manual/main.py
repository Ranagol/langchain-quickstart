# Evaluate an agent: right tool, right parameters, good answer?
#
# Run it from the project folder with:
#   uv run --env-file .env python -m tool_evaluation_manual.main
#
# WHY: when an agent gets a question, it must decide WHICH tool to call and WHAT PARAMETERS to pass.
# Imagine the question "What's the average salary for a data scientist in Berlin?" The agent should call
# compare_salaries. But it can fail in different ways:
#   - It calls search_jobs instead.                              (wrong tool)
#   - It calls the right tool, but with "Germany", not "Berlin". (wrong parameter)
#   - It calls no tool, and makes up a number.                   (no tool)
#
# And even with the right tool call, the final answer can be bad. So we measure three things:
#   1. Did the agent call the right tool?    -> code
#   2. Did it pass the right parameters?     -> code
#   3. Is the final answer good?             -> LLM as a judge
#
# Tools and parameters have a clear right answer, so code can check them. This is called a deterministic
# check. It is fast and free. The quality of an answer has no clear right answer, so there we need an LLM.
#
# main() shows all 16 steps. To see the details of a step, open the file that its function comes from.

import os
from datetime import datetime

from langchain.agents import create_agent
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from tool_evaluation_manual.calculate_accuracy import (
    calculate_answer_quality,
    calculate_parameter_accuracy,
    calculate_tool_accuracy,
    group_by_difficulty,
)
from tool_evaluation_manual.check_tool_call import (
    check_params_correctness,
    check_tool_correctness,
    get_tool_calls,
)
from tool_evaluation_manual.compare_runs import (
    load_all_runs,
    print_changes_between_runs,
    print_scores_of_all_runs,
)
from tool_evaluation_manual.judge_answer import JUDGE_PROMPT, judge_answer
from tool_evaluation_manual.openrouter_costs import (
    get_money_left,
    get_money_left_after_run,
    print_costs,
)
from tool_evaluation_manual.print_results import (
    print_accuracy,
    print_accuracy_per_difficulty,
    print_all_results,
    print_answer,
    print_result,
    print_title,
)
from tool_evaluation_manual.save_run import save_run
from tool_evaluation_manual.test_cases import TEST_CASES
from tool_evaluation_manual.tools import analyze_resume, compare_salaries, search_jobs

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Cost per 1 million input / output tokens (December 2026)
AGENT_MODEL_NAME = "anthropic/claude-haiku-5.5"  # $0.10 / $0.50
JUDGE_MODEL_NAME = "anthropic/claude-sonnet-5.5"  # $2.00 / $10.00

# This prompt decides when the agent uses a tool. A model may think that a question is too simple for
# a tool, and answer it directly. If you want a tool call for simple questions too, change this prompt.
CAREER_AGENT_PROMPT = (
    "You are a career consultant. Use your tools when you need "
    "real data. For general advice questions, respond directly "
    "without calling tools. "
    "The user can't reply, so don't ask for missing details. "
    "Make a reasonable assumption, and say in your answer what you assumed."
)

# Saved with every run, so that we can see later what was different.
RUN_SETTINGS = {
    "agent_model": AGENT_MODEL_NAME,
    "agent_prompt": CAREER_AGENT_PROMPT,
    "search_jobs_description": search_jobs.description,
    "compare_salaries_description": compare_salaries.description,
    "analyze_resume_description": analyze_resume.description,
    # Keep the judge the same in all runs. With another judge, we can't compare the answer quality.
    "judge_model": JUDGE_MODEL_NAME,
    "judge_prompt": JUDGE_PROMPT,
}


def main() -> None:
    # 1. Check the money: how much is left on our OpenRouter key?
    money_before = get_money_left()

    # 2. Name this run after its start time, and write down what is different this time
    run_name = datetime.now().strftime("%Y-%m-%d_%H:%M")
    what_was_changed = input("What did you change since the last run? ")

    # ---------- CREATE THE AGENT ----------

    # 3. The model: the LLM that chooses the tools
    model = ChatOpenAI(
        model=AGENT_MODEL_NAME,
        base_url=OPENROUTER_URL,
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    )

    # 4. The agent that we want to test: a career consultant with three tools
    agent = create_agent(
        model=model,
        tools=[search_jobs, compare_salaries, analyze_resume],
        system_prompt=CAREER_AGENT_PROMPT,
    )

    # 5. The judge: a second, stronger model. It evaluates only the final answers.
    judge_model = ChatOpenAI(
        model=JUDGE_MODEL_NAME,
        base_url=OPENROUTER_URL,
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    )

    # ---------- USE THE AGENT, once for every test case ----------

    print_title("THE AGENT: tool calls and answers")

    results = []

    # For every test case, we will send a request to the llm, so it can be later evaluated
    for test_case in TEST_CASES:

        # 6. Ask the agent a question. It decides if it needs a tool, and which one.
        response = agent.invoke({"messages": [{"role": "user", "content": test_case["query"]}]})

        # 7. Find the tool calls in the agent's response
        tool_calls = get_tool_calls(response["messages"])

        # ---------- EVALUATE THE AGENT ----------

        # 8. Code: did the agent call the right tool?
        is_tool_correct = check_tool_correctness(test_case["expected_tool"], tool_calls)

        # 9. Code: did it pass the right parameters? None = this test case has no parameters to compare
        are_params_correct = check_params_correctness(test_case, tool_calls)

        # 10. LLM as a judge: is the final answer good?
        verdict = judge_answer(judge_model, test_case["query"], response["messages"])

        # ---------- SAVE THE RESULT ----------

        # 11. Put everything about this test case in one place
        test_case_data = {
            "query": test_case["query"],
            "difficulty": test_case["difficulty"],
            "expected_tool": test_case["expected_tool"],
            "expected_params": test_case["expected_params"],
            "tool_calls": tool_calls,
            "answer": response["messages"][-1].text,
            "tool_correct": is_tool_correct,
            "params_correct": are_params_correct,
            "answer_good": verdict.is_good,
            "judge_reason": verdict.reason,
        }
        results.append(test_case_data)

    # 12. Score: how many tools and parameters were right, and how many answers were good?
    tool_accuracy = calculate_tool_accuracy(results)
    parameter_accuracy = calculate_parameter_accuracy(results)
    answer_quality = calculate_answer_quality(results)
    print_accuracy(tool_accuracy, parameter_accuracy, answer_quality)

    # 13. Look closer: which difficulty is a problem, and which test cases failed?
    results_per_difficulty = group_by_difficulty(results)
    print_accuracy_per_difficulty(results_per_difficulty)
    print_all_results(results)

    # ---------- COMPARE WITH EARLIER RUNS ----------

    # 14. Save this run into a file
    scores = {
        "tool_accuracy": tool_accuracy,
        "parameter_accuracy": parameter_accuracy,
        "answer_quality": answer_quality,
    }
    save_run(run_name, what_was_changed, RUN_SETTINGS, scores, results)

    # 15. Compare all runs: did our changes help?
    all_runs = load_all_runs()
    print_scores_of_all_runs(all_runs)
    print_changes_between_runs(all_runs)

    # 16. Check the money again, and show what this run cost
    money_after = get_money_left_after_run()
    print_costs(money_before, money_after)

    # Not a step of the evaluation: LangSmith traces are sent in the background, so wait for them.
    # wait_for_all_tracers()


main()




