# Shows the conversation in the terminal while it happens.


def print_conversation_title(scenario: str) -> None:
    print(f"\n---------- NEW CONVERSATION: {scenario} ----------")


def print_question_and_answer(
        question: str,
        answer: str
) -> None:
    print(f"\nUSER:      {question}\nASSISTANT: {answer}")
