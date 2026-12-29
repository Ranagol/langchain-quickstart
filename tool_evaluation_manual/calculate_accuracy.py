# Turns the single results into scores from 0 to 1. For example, 0.93 means: 93% were correct.


# Did the agent pick the right tool (or correctly use no tool)?
def calculate_tool_accuracy(results: list[dict]) -> float:
    correct_tools = 0
    for result in results:
        if result["tool_correct"]:
            correct_tools += 1
    return correct_tools / len(results)


# Did the agent pass the right parameters (or correctly no parameters)?
# It counts only the test cases where we can check the parameters.
def calculate_parameter_accuracy(results: list[dict]) -> float:
    checked_params = 0
    correct_params = 0
    for result in results:
        if result["params_correct"] is not None:
            checked_params += 1
            if result["params_correct"]:
                correct_params += 1
    return correct_params / checked_params


# How many answers were good? The LLM judge decided this for every answer.
def calculate_answer_quality(results: list[dict]) -> float:
    good_answers = 0
    for result in results:
        if result["answer_good"]:
            good_answers += 1
    return good_answers / len(results)


# Returns one list of results for every difficulty: {"easy": [...], "medium": [...], ...}
def group_by_difficulty(results: list[dict]) -> dict[str, list[dict]]:
    results_per_difficulty = {}
    for result in results:
        difficulty = result["difficulty"]
        if difficulty not in results_per_difficulty:
            results_per_difficulty[difficulty] = []
        results_per_difficulty[difficulty].append(result)
    return results_per_difficulty
