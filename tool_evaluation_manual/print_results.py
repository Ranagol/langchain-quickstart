# Shows everything in the terminal. Nothing is evaluated here.

from tool_evaluation_manual.calculate_accuracy import calculate_tool_accuracy
from tool_evaluation_manual.judge_answer import Verdict


def print_title(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_result(result: dict) -> None:
    print(f"\nQUESTION: {result['query']}")
    if not result["tool_calls"]:
        print("TOOL:     None")
    for tool_call in result["tool_calls"]:
        print(f"TOOL:     {tool_call['name']} {tool_call['args']}")


def print_answer(
        answer: str,
        verdict: Verdict
) -> None:
    print(f"ANSWER:   {answer}")
    print(f"JUDGE:    {pass_or_fail(verdict.is_good)}, {verdict.reason}")


def print_accuracy(
        tool_accuracy: float,
        parameter_accuracy: float,
        answer_quality: float
) -> None:
    print_title("ACCURACY: the big picture")
    # :.0% prints 0.93 as 93%
    print(f"Tool selection accuracy: {tool_accuracy:.0%}")
    print(f"Parameter accuracy:      {parameter_accuracy:.0%}")
    print(f"Answer quality:          {answer_quality:.0%}")


def print_accuracy_per_difficulty(results_per_difficulty: dict[str, list[dict]]) -> None:
    print_title("ACCURACY PER DIFFICULTY: where does the agent struggle?")
    for difficulty, results in results_per_difficulty.items():
        tool_accuracy = calculate_tool_accuracy(results)
        # :10 fills the word up to 10 characters, so that the lines are aligned
        print(f"{difficulty:10} {tool_accuracy:.0%} tool accuracy ({len(results)} cases)")


def print_all_results(results: list[dict]) -> None:
    print_title("ALL RESULTS: every test case")
    for result in results:
        print(f"\n{result['query'][:70]}")
        print(f"[{pass_or_fail(result['tool_correct'])}] Tool")
        print(f"       Expected: {result['expected_tool']}")
        if result["params_correct"] is not None:
            print(f"[{pass_or_fail(result['params_correct'])}] Parameters")
            print(f"       Expected: {result['expected_params']}")
        for tool_call in result["tool_calls"]:
            print(f"       Got:      {tool_call['name']} {tool_call['args']}")
        print(f"[{pass_or_fail(result['answer_good'])}] Answer")
        print(f"       {result['judge_reason']}")


def pass_or_fail(is_correct: bool) -> str:
    if is_correct:
        return "PASS"
    return "FAIL"
