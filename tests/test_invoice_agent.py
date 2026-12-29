"""Tests of the final project (exercise 8). No LLM needed."""

from importlib import import_module

import pytest
from smolagents import ChatMessage, Model

ex5 = import_module("05_invoice_agent")

ITEMS = [
    {"name": "keyboard", "quantity": 2, "unit_price": 3500},
    {"name": "mouse", "quantity": 3, "unit_price": 1200},
    {"name": "monitor", "quantity": 1, "unit_price": 42000},
]


def test_sample_invoice_numbers():
    subtotal = ex5.calculate_subtotal(ITEMS)
    tax = ex5.calculate_tax(subtotal, 16)
    assert (subtotal, tax) == (52600, 8416)
    assert ex5.calculate_final_amount(subtotal, tax, 1000) == 60016


def test_summary_shows_totals():
    summary = ex5.generate_invoice_summary("Ali Traders", ITEMS, 16, 1000)
    for text in ("Ali Traders", "52,600.00", "8,416.00", "-1,000.00", "60,016.00"):
        assert text in summary


def test_summary_hides_zero_discount():
    assert "Discount" not in ex5.generate_invoice_summary("Ali Traders", ITEMS, 16, 0)


@pytest.mark.parametrize(
    "items, message",
    [
        ([], "items is empty"),
        ([{"name": "pen"}], "missing keys"),
        ([{"name": "pen", "quantity": 0, "unit_price": 5}], "quantity must be > 0"),
        ([{"name": "pen", "quantity": 1, "unit_price": -5}], "unit_price >= 0"),
    ],
)
def test_subtotal_rejects_bad_items(items, message):
    with pytest.raises(ValueError, match=message):
        ex5.calculate_subtotal(items)


@pytest.mark.parametrize("rate", [-1, 101])
def test_tax_rejects_out_of_range_rate(rate):
    with pytest.raises(ValueError, match="must be 0-100"):
        ex5.calculate_tax(100, rate)


def test_final_amount_rejects_negative_discount():
    with pytest.raises(ValueError, match="discount must not be negative"):
        ex5.calculate_final_amount(50, 8, -1)


def test_final_amount_rejects_discount_above_total():
    with pytest.raises(ValueError, match="discount 500 is more than"):
        ex5.calculate_final_amount(50, 8, 500)


def test_summary_rejects_discount_above_total():
    pen = [{"name": "pen", "quantity": 1, "unit_price": 50}]
    with pytest.raises(ValueError, match="discount 500 is more than"):
        ex5.generate_invoice_summary("Omar", pen, 16, 500)


def test_discount_may_equal_total():
    # 0.1 + 0.2 is 0.30000000000000004 in floats; it must still equal 0.3.
    assert ex5.calculate_final_amount(50, 8, 58) == 0
    assert ex5.calculate_final_amount(0.3, 0, 0.1 + 0.2) == 0


def test_instructions_cover_no_tax_requests():
    # Only checks that the rule is there; obeying it is up to the LLM.
    assert 'If the customer says "no tax", use tax_percentage=0.' in ex5.INSTRUCTIONS
    # The 3B model ignored the rule until the example repeated it.
    assert 'tax_percentage = 16  # 0 if the customer says "no tax"' in ex5.INSTRUCTIONS


class CopyExampleModel(Model):
    """Stands in for the LLM: replies with the example from the instructions."""

    def generate(self, messages, **kwargs):
        example = ex5.INSTRUCTIONS.split("following this example:")[1]
        return ChatMessage(role="assistant", content=example)


def test_example_in_instructions_runs_in_one_step(monkeypatch):
    # The LLM copies this example, so it must be valid for the real agent.
    monkeypatch.setattr(ex5, "get_model", CopyExampleModel)
    agent = ex5.build_agent()
    agent.max_steps = 1
    result = agent.run("Create the example invoice")

    steps = [s for s in agent.memory.steps if hasattr(s, "code_action")]
    assert [s.error for s in steps] == [None]
    # 10 * 50 + 2 * 300 = 1100, plus 16% tax = 1276
    assert "1,276.00" in result
    assert "\n\nExplanation: " in result
