# Shows how much money one run costs: the money left on our OpenRouter key before and after the run.
#
# Asking OpenRouter for these numbers is free, because no LLM is called.

import os
import time

import httpx

KEY_INFO_URL = "https://openrouter.ai/api/v1/key"

# OpenRouter may need a moment to count the last LLM calls. If the cost looks too low, wait longer.
SECONDS_TO_WAIT = 10


def get_money_left() -> float:
    api_key = os.environ["OPENROUTER_API_KEY"]
    response = httpx.get(KEY_INFO_URL, headers={"Authorization": f"Bearer {api_key}"})
    # Stop with an error if OpenRouter refuses the request
    response.raise_for_status()
    # Our key has a spending limit. This is the part of the limit that is not used yet.
    return response.json()["data"]["limit_remaining"]


def get_money_left_after_run() -> float:
    wait_with_countdown()
    return get_money_left()


# Shows the seconds that are left, so that we see that the script is not frozen.
def wait_with_countdown() -> None:
    print()
    for seconds_left in range(SECONDS_TO_WAIT, 0, -1):
        # "\r" goes back to the start of the line, so every number overwrites the one before it.
        # flush=True shows the text immediately. :2 keeps the line equally long for 10 and for 9.
        print(f"\rWaiting for OpenRouter to count the costs: {seconds_left:2} seconds", end="", flush=True)
        time.sleep(1)
    print()


def print_costs(
        money_before: float,
        money_after: float
) -> None:
    print("\nOPENROUTER COSTS")
    print(f"Left before the run: ${money_before:.4f}")
    print(f"Left after the run:  ${money_after:.4f}")
    print(f"This run cost:       ${money_before - money_after:.4f}")
