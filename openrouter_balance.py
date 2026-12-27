# Show how much money is left on my OpenRouter API key.
#
# Run it from the project folder with:
#   uv run --env-file .env openrouter_balance.py
#
# The key belongs to the school's account, so OpenRouter does not let us see the balance of the
# whole account. But the key has its own spending limit, and we can see how much of it is left.

import os

import httpx

KEY_INFO_URL = "https://openrouter.ai/api/v1/key"


def get_key_info() -> None:
    api_key = os.environ["OPENROUTER_API_KEY"]
    response = httpx.get(KEY_INFO_URL, headers={"Authorization": f"Bearer {api_key}"})
    # Stop with an error if OpenRouter refuses the request
    response.raise_for_status()
    key_info = response.json()["data"]
    print(f"Limit: ${key_info['limit']:.2f}")
    print(f"Used:  ${key_info['usage']:.2f}")
    print(f"Left:  ${key_info['limit_remaining']:.2f}")


get_key_info()



