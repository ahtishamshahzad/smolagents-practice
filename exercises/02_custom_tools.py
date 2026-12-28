"""
Exercise 2 — Invoice calculator tool       (concept: TOOLS)
Exercise 3 — Temperature converter tool    (concept: ACTIONS)

A TOOL is a normal Python function the agent is allowed to call.
An ACTION is the agent actually calling it: the LLM writes code like
    result = convert_temperature(100, "C", "F")
and the agent executes that code.

How the LLM knows a tool exists: smolagents reads the function's
name, type hints and docstring, and puts them in the system prompt.
So the docstring MUST describe every argument in an "Args:" section,
otherwise @tool raises an error.

Run:  uv run exercises/02_custom_tools.py
"""

from smolagents import CodeAgent, tool

from common import get_model, print_trace


# ---------------------------------------------------------------------
# Exercise 2: invoice calculator tool
# ---------------------------------------------------------------------
@tool
def calculate_invoice(subtotal: float, tax_percentage: float) -> dict:
    """
    Calculate tax and the final amount of an invoice.

    Args:
        subtotal: Invoice amount before tax, e.g. 50000.
        tax_percentage: Tax rate in percent, e.g. 16 for 16%.

    Returns:
        A dict with subtotal, tax and total.
    """
    tax = subtotal * tax_percentage / 100
    # Returning a dict (not just a number) gives the LLM labelled data,
    # which makes it easier for it to explain the result.
    return {
        "subtotal": round(subtotal, 2),
        "tax": round(tax, 2),
        "total": round(subtotal + tax, 2),
    }


# ---------------------------------------------------------------------
# Exercise 3: temperature converter tool
# ---------------------------------------------------------------------
@tool
def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """
    Convert a temperature between Celsius (C), Fahrenheit (F) and Kelvin (K).

    Args:
        value: The temperature number to convert.
        from_unit: Unit of the input: "C", "F" or "K".
        to_unit: Unit to convert to: "C", "F" or "K".

    Returns:
        The converted temperature, rounded to 2 decimals.
    """
    from_unit, to_unit = from_unit.upper(), to_unit.upper()

    # Step 1: convert whatever we got into Celsius.
    if from_unit == "C":
        celsius = value
    elif from_unit == "F":
        celsius = (value - 32) * 5 / 9
    elif from_unit == "K":
        celsius = value - 273.15
    else:
        raise ValueError(f"Unknown unit '{from_unit}'. Use C, F or K.")

    # Step 2: convert Celsius into the target unit.
    if to_unit == "C":
        result = celsius
    elif to_unit == "F":
        result = celsius * 9 / 5 + 32
    elif to_unit == "K":
        result = celsius + 273.15
    else:
        raise ValueError(f"Unknown unit '{to_unit}'. Use C, F or K.")

    return round(result, 2)


if __name__ == "__main__":
    # Tools are plain functions, so you can test them WITHOUT the LLM first.
    # Always do this: if the tool is wrong, the agent will be wrong too.
    print("Direct tool test:", calculate_invoice(50000, 16))
    print("Direct tool test:", convert_temperature(100, "C", "F"), "F")

    model = get_model()

    # --- Exercise 2: agent with the invoice tool -----------------------
    invoice_agent = CodeAgent(tools=[calculate_invoice], model=model, max_steps=4)
    result = invoice_agent.run(
        "An invoice has a subtotal of 50000 PKR and 16% sales tax. "
        "Use the calculate_invoice tool, then call final_answer with the "
        "dict it returns."
    )
    print_trace(invoice_agent)
    print("EXERCISE 2 ANSWER:", result)

    # --- Exercise 3: agent with the temperature tool -------------------
    # Note we don't say "use the tool": the LLM reads the tool list and
    # chooses the action on its own. (If a small model ignores the tool,
    # name it in the task, as Exercise 2 does.)
    temp_agent = CodeAgent(tools=[convert_temperature], model=model, max_steps=4)
    result = temp_agent.run("It is 98.6 degrees Fahrenheit. What is that in Celsius?")
    print_trace(temp_agent)
    print("EXERCISE 3 ANSWER:", result)
