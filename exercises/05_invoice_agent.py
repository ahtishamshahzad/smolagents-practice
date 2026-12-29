"""
Exercise 8 — Final project: Invoice Assistant Agent
Unit 1 concept: a COMPLETE agent (brain + tools + instructions + loop).

The agent can:
  1. Receive invoice details      -> you type them in plain English
  2. Calculate subtotal and tax   -> calculate_subtotal, calculate_tax
  3. Calculate the final amount   -> calculate_final_amount
  4. Generate an invoice summary  -> generate_invoice_summary
  5. Explain the calculation      -> required by the instructions

Design idea: the LLM is good at UNDERSTANDING text, bad at exact math.
So all math lives in tools (exact Python), and the LLM only extracts the
details and decides which tool to call in which order.

Run:  uv run exercises/05_invoice_agent.py
      (press Enter at the prompt to use the sample invoice)
"""

from smolagents import CodeAgent, tool

from common import get_model, print_trace


# ---------------------------------------------------------------------
# Plain helper functions: the single source of truth for the math.
# The tools below call these, so the summary can never disagree with
# the numbers the agent calculated.
# ---------------------------------------------------------------------
def _validate_items(items: list) -> None:
    if not items:
        raise ValueError("items is empty. Pass at least one item.")
    for item in items:
        missing = {"name", "quantity", "unit_price"} - set(item)
        if missing:
            raise ValueError(f"Item {item} is missing keys: {sorted(missing)}.")
        if item["quantity"] <= 0 or item["unit_price"] < 0:
            raise ValueError(f"Item {item['name']}: quantity must be > 0 and unit_price >= 0.")


def _subtotal(items: list) -> float:
    _validate_items(items)
    return round(sum(i["quantity"] * i["unit_price"] for i in items), 2)


def _tax(subtotal: float, tax_percentage: float) -> float:
    if not 0 <= tax_percentage <= 100:
        raise ValueError(f"tax_percentage must be 0-100 (16 means 16%), got {tax_percentage}.")
    return round(subtotal * tax_percentage / 100, 2)


def _final(subtotal: float, tax: float, discount: float) -> float:
    if discount < 0:
        raise ValueError("discount must not be negative.")
    final = round(subtotal + tax - discount, 2)
    if final < 0:
        raise ValueError(f"discount {discount} is more than subtotal + tax ({subtotal + tax:.2f}).")
    return final


# ---------------------------------------------------------------------
# Tools: what the agent is allowed to call.
# Lesson learned while testing: small models get confused when tools
# return nested dicts that must be passed into other tools. So every
# calculation tool returns ONE plain number.
# ---------------------------------------------------------------------
@tool
def calculate_subtotal(items: list) -> float:
    """
    Add up quantity * unit_price for every item.

    Args:
        items: List of item dicts, each with "name", "quantity" and "unit_price",
            e.g. [{"name": "Mouse", "quantity": 2, "unit_price": 1500}].

    Returns:
        The subtotal (a number).
    """
    return _subtotal(items)


@tool
def calculate_tax(subtotal: float, tax_percentage: float) -> float:
    """
    Calculate the tax amount for a subtotal.

    Args:
        subtotal: The number returned by calculate_subtotal.
        tax_percentage: Tax rate in percent, e.g. 16 for 16%.

    Returns:
        The tax amount (a number).
    """
    return _tax(subtotal, tax_percentage)


@tool
def calculate_final_amount(subtotal: float, tax: float, discount: float) -> float:
    """
    Calculate the amount the customer pays: subtotal + tax - discount.

    Args:
        subtotal: The number returned by calculate_subtotal.
        tax: The number returned by calculate_tax.
        discount: Flat discount in money (not percent). Use 0 if there is none.

    Returns:
        The final amount (a number).
    """
    return _final(subtotal, tax, discount)


@tool
def generate_invoice_summary(customer_name: str, items: list, tax_percentage: float, discount: float) -> str:
    """
    Build a formatted text invoice table.

    Args:
        customer_name: Name of the customer.
        items: The same items list given to calculate_subtotal.
        tax_percentage: Tax rate in percent, e.g. 16.
        discount: Flat discount in money. Use 0 if there is none.

    Returns:
        The invoice as a multi-line string.
    """
    # Recalculate with the same helpers, so totals always match.
    subtotal = _subtotal(items)
    tax = _tax(subtotal, tax_percentage)
    final = _final(subtotal, tax, discount)

    # Formatting is done in code, not by the LLM, so it is always identical.
    out = [
        "=" * 52,
        f"INVOICE  -  Customer: {customer_name}",
        "=" * 52,
        f"{'Item':<20}{'Qty':>6}{'Unit':>12}{'Total':>14}",
        "-" * 52,
    ]
    for i in items:
        out.append(
            f"{i['name']:<20}{i['quantity']:>6}"
            f"{i['unit_price']:>12,.2f}{i['quantity'] * i['unit_price']:>14,.2f}"
        )
    out += [
        "-" * 52,
        f"{'Subtotal':<38}{subtotal:>14,.2f}",
        f"{f'Tax ({tax_percentage}%)':<38}{tax:>14,.2f}",
    ]
    if discount:
        out.append(f"{'Discount':<38}{-discount:>14,.2f}")
    out += ["=" * 52, f"{'TOTAL (PKR)':<38}{final:>14,.2f}", "=" * 52]
    return "\n".join(out)


# ---------------------------------------------------------------------
# Instructions: the exact workflow, with an example the LLM can copy.
# The example needs the <code> tags (smolagents only runs code inside them)
# and "\\n" (a plain "\n" here would put a real line break inside the quotes).
# ---------------------------------------------------------------------
INSTRUCTIONS = """
You are an Invoice Assistant. Currency is PKR. Use 16% tax if no rate is given, and discount 0 if none is given.
If the customer says "no tax", use tax_percentage=0.
Never do the math yourself and never define your own functions: only call the provided tools.
List each item exactly once, exactly as the customer described it.
Solve the whole task in ONE code block, following this example:

<code>
items = [
    {"name": "Pen", "quantity": 10, "unit_price": 50},
    {"name": "Notebook", "quantity": 2, "unit_price": 300},
]
tax_percentage = 16  # 0 if the customer says "no tax"
subtotal = calculate_subtotal(items=items)
tax = calculate_tax(subtotal=subtotal, tax_percentage=tax_percentage)
final = calculate_final_amount(subtotal=subtotal, tax=tax, discount=0)
summary = generate_invoice_summary(customer_name="Example Shop", items=items, tax_percentage=tax_percentage, discount=0)
explanation = (
    f"Explanation: The subtotal is the sum of quantity x unit price for each item = PKR {subtotal:,.2f}. "
    f"Tax is {tax_percentage}% of the subtotal = PKR {tax:,.2f}. "
    f"Final amount = subtotal + tax - discount = PKR {final:,.2f}."
)
final_answer(summary + "\\n\\n" + explanation)
</code>
"""

SAMPLE_INVOICE = (
    "Create an invoice for Ali Traders: 2 keyboards at 3500 each, "
    "3 mice at 1200 each and 1 monitor at 42000. Apply 16% sales tax "
    "and a discount of 1000."
)


def build_agent() -> CodeAgent:
    return CodeAgent(
        tools=[calculate_subtotal, calculate_tax, calculate_final_amount, generate_invoice_summary],
        model=get_model(),
        instructions=INSTRUCTIONS,
        max_steps=10,  # 4 tool calls + final answer + room to recover from errors
    )


if __name__ == "__main__":
    # 1. Receive invoice details from the user.
    print("Describe the invoice (or press Enter for the sample):")
    print("  sample:", SAMPLE_INVOICE)
    request = input("> ").strip() or SAMPLE_INVOICE

    agent = build_agent()
    result = agent.run(request)  # 2-5 happen inside the agent loop

    print_trace(agent)
    print(result)
