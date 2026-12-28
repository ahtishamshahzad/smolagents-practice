"""
Exercise 4 — Agent that uses two tools            (concept: THINK -> ACT -> OBSERVE)
Exercise 6 — Agent that handles incorrect input   (concept: ERRORS & OBSERVATIONS)
Exercise 7 — Agent that completes a multi-step task (concept: THE AGENT LOOP)

The agent loop, every step:
  THINK   : the LLM reads the task + everything observed so far
  ACT     : it writes code that calls one or more tools
  OBSERVE : the agent runs the code; printed output (or the error!)
            is added to memory for the next THINK
...until the code calls final_answer(...).

Run all three:      uv run exercises/03_multiple_tools.py
Run just one:       uv run exercises/03_multiple_tools.py 6
"""

import sys

from smolagents import CodeAgent, tool

from common import get_model, print_trace

# Fixed demo exchange rates (1 unit of currency -> PKR).
# Real apps would call an API; fixed numbers keep results predictable.
RATES_TO_PKR = {"PKR": 1.0, "USD": 280.0, "EUR": 300.0, "GBP": 355.0}


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """
    Convert money between currencies using fixed demo rates.

    Args:
        amount: The amount of money to convert. Must not be negative.
        from_currency: 3-letter code of the input currency: PKR, USD, EUR or GBP.
        to_currency: 3-letter code of the output currency: PKR, USD, EUR or GBP.

    Returns:
        The converted amount, rounded to 2 decimals.
    """
    # Ex 6: validate input and raise CLEAR errors.
    # smolagents does not crash on a tool error: the error text becomes the
    # OBSERVATION of that step, the LLM reads it, and writes better code
    # next step. So the message should say exactly how to fix the call.
    if amount < 0:
        raise ValueError(f"amount must not be negative, got {amount}.")
    from_currency, to_currency = from_currency.upper(), to_currency.upper()
    for code in (from_currency, to_currency):
        if code not in RATES_TO_PKR:
            raise ValueError(
                f"Unknown currency '{code}'. Use one of: {', '.join(RATES_TO_PKR)} "
                "(3-letter codes, e.g. 'EUR' not 'euro')."
            )
    in_pkr = amount * RATES_TO_PKR[from_currency]
    return round(in_pkr / RATES_TO_PKR[to_currency], 2)


@tool
def apply_discount(amount: float, discount_percentage: float) -> float:
    """
    Reduce an amount by a discount percentage.

    Args:
        amount: The original amount.
        discount_percentage: Discount in percent between 0 and 100, e.g. 10 for 10%.

    Returns:
        The amount after the discount, rounded to 2 decimals.
    """
    if not 0 <= discount_percentage <= 100:
        raise ValueError(
            f"discount_percentage must be between 0 and 100, got {discount_percentage}. "
            "Pass 10 for 10%, not 0.1 or 1000."
        )
    return round(amount * (1 - discount_percentage / 100), 2)


@tool
def add_tax(amount: float, tax_percentage: float) -> float:
    """
    Add tax to an amount.

    Args:
        amount: The amount before tax.
        tax_percentage: Tax rate in percent, e.g. 16 for 16%.

    Returns:
        The amount including tax, rounded to 2 decimals.
    """
    if tax_percentage < 0:
        raise ValueError(f"tax_percentage must not be negative, got {tax_percentage}.")
    return round(amount * (1 + tax_percentage / 100), 2)


def exercise_4(model):
    """Two tools: the agent must discount first, then convert currency."""
    agent = CodeAgent(tools=[apply_discount, convert_currency], model=model, max_steps=5)
    result = agent.run(
        "A laptop costs 1000 USD. Use the apply_discount tool to apply a 10% "
        "discount, then use the convert_currency tool to convert the "
        "discounted price to PKR."
    )
    print_trace(agent)  # look at how each OBSERVE feeds the next THINK
    print("EXERCISE 4 ANSWER:", result, "  (expected: 252000.0 PKR)")


def exercise_6(model):
    """Bad input on purpose: 'euros' is not a valid code.

    Watch the trace: one step will show an ERROR from convert_currency,
    and the next step should retry with 'EUR'.
    """
    agent = CodeAgent(tools=[convert_currency], model=model, max_steps=5)
    result = agent.run(
        "Call convert_currency with exactly these values first: amount=500, "
        "from_currency='euros', to_currency='PKR'. If the tool reports an "
        "error, read it, fix the arguments and try again."
    )
    print_trace(agent)
    print("EXERCISE 6 ANSWER:", result, "  (expected: 150000.0 PKR)")


def exercise_7(model):
    """Multi-step: four dependent calculations, each using the previous result."""
    agent = CodeAgent(
        tools=[apply_discount, add_tax, convert_currency],
        model=model,
        max_steps=8,  # more steps allowed because the task is longer
    )
    result = agent.run(
        "Work step by step, using ONLY the provided tools (no imports, no guessed rates): "
        "1) A customer buys goods worth 200 GBP. "
        "2) Convert that to PKR with convert_currency. "
        "3) Apply a 5% loyalty discount with apply_discount. "
        "4) Add 16% sales tax with add_tax. "
        "Give the final amount in PKR and list the result of every step."
    )
    print_trace(agent)
    print("EXERCISE 7 ANSWER:", result, "  (expected final: 78242.0 PKR)")


if __name__ == "__main__":
    # Quick direct tests of the tools (no LLM needed).
    print("Direct test:", apply_discount(1000, 10), "->", convert_currency(900, "USD", "PKR"))

    model = get_model()
    exercises = {"4": exercise_4, "6": exercise_6, "7": exercise_7}
    chosen = sys.argv[1:] or list(exercises)  # no argument -> run all
    for number in chosen:
        print(f"\n########## EXERCISE {number} ##########")
        exercises[number](model)
