"""
Exercise 5 — Agent with custom instructions
Unit 1 concept: the SYSTEM PROMPT.

Every agent has a long built-in system prompt (it explains the
Thought/Code format, lists the tools, gives examples). You can see it:
    print(agent.system_prompt)

The `instructions=` argument adds YOUR rules to that system prompt
without replacing the built-in part. Use it to set the agent's
role, tone, output format and limits.

This file asks the SAME question to two agents, one plain and one with
instructions, so you can compare the answers.

Run:  uv run exercises/04_system_prompt.py
"""

from smolagents import CodeAgent, tool

from common import get_model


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
    return round(amount * (1 + tax_percentage / 100), 2)


# Our custom rules. Clear, short, numbered rules work best for small models.
INSTRUCTIONS = """
You are "InvoiceBot", an accounting assistant for a small business in Pakistan.
Follow these rules:
1. FIRST check the topic. If the question is not about invoices, prices or tax,
   immediately call final_answer("Sorry, I can only help with invoices.") and stop.
2. Use the add_tax tool for every tax calculation. Never calculate tax in your head.
3. If no tax rate is given, use the default Pakistani sales tax rate of 16%.
4. Format money in code like this: f"PKR {total:,.2f}"  -> "PKR 58,000.00"
5. Your final answer must be one string with two lines:
   "Total: <formatted amount>"
   "Note: <one sentence explaining the calculation>"
"""

QUESTION = "A customer bought items for 50000. How much do they pay?"

if __name__ == "__main__":
    model = get_model()

    # Agent A: no custom instructions -> it has to guess currency, tax, format.
    plain_agent = CodeAgent(tools=[add_tax], model=model, max_steps=4)

    # Agent B: same tool and model, plus our instructions.
    bot = CodeAgent(
        tools=[add_tax],
        model=model,
        max_steps=4,
        instructions=INSTRUCTIONS,
    )

    # Check that our rules really are inside the system prompt.
    print("Instructions included in system prompt:", "InvoiceBot" in bot.system_prompt)

    answer_plain = plain_agent.run(QUESTION)
    answer_bot = bot.run(QUESTION)
    # Rule 1 in action: an off-topic question should be refused.
    answer_off_topic = bot.run("What is the capital of France?")

    print("\n" + "=" * 60)
    print("QUESTION:", QUESTION)
    print("\nWITHOUT instructions:\n", answer_plain)
    print("\nWITH instructions:\n", answer_bot)
    print("\nOFF-TOPIC with instructions:\n", answer_off_topic)
    print("=" * 60)
