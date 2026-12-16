import json

from config import BASE_DIR


PRICE_FILE = BASE_DIR / "model_prices.json"


def calculate_cost(model_calls):

    # Return unknown if prices were not configured
    if not PRICE_FILE.exists():
        return None

    with open(
        PRICE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        prices = json.load(file)

    total_cost = 0

    for call in model_calls:

        model = call["model"]

        if model not in prices:
            return None

        input_tokens = call.get("input_tokens")

        # Use an approximation only when exact counts
        # are not available
        if input_tokens is None:

            input_tokens = call.get(
                "estimated_input_tokens"
            )

        output_tokens = call.get("output_tokens")

        thinking_tokens = (
            call.get("thinking_tokens") or 0
        )

        input_price = prices[model].get(
            "input_price"
        )

        output_price = prices[model].get(
            "output_price"
        )

        if None in [
            input_tokens,
            output_tokens,
            input_price,
            output_price
        ]:
            return None

        input_cost = (
            input_tokens * input_price
        ) / 1_000_000

        output_cost = (
            (output_tokens + thinking_tokens)
            * output_price
        ) / 1_000_000

        total_cost += input_cost + output_cost

    return round(total_cost, 8)