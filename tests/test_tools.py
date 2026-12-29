"""Direct tests of the tools in exercises 2-7 (no LLM needed)."""

from importlib import import_module

import pytest

# File names start with a digit, so a normal `import` statement can't load them.
ex2 = import_module("02_custom_tools")
ex3 = import_module("03_multiple_tools")
ex4 = import_module("04_system_prompt")


def test_calculate_invoice():
    assert ex2.calculate_invoice(50000, 16) == {"subtotal": 50000, "tax": 8000, "total": 58000}


@pytest.mark.parametrize(
    "value, from_unit, to_unit, expected",
    [(100, "C", "F", 212), (98.6, "F", "C", 37), (0, "K", "C", -273.15), (0, "c", "k", 273.15)],
)
def test_convert_temperature(value, from_unit, to_unit, expected):
    assert ex2.convert_temperature(value, from_unit, to_unit) == expected


@pytest.mark.parametrize("from_unit, to_unit", [("X", "C"), ("C", "X")])
def test_convert_temperature_rejects_unknown_unit(from_unit, to_unit):
    with pytest.raises(ValueError, match="Unknown unit 'X'"):
        ex2.convert_temperature(1, from_unit, to_unit)


def test_convert_currency():
    assert ex3.convert_currency(900, "USD", "PKR") == 252000
    assert ex3.convert_currency(280, "pkr", "usd") == 1


def test_convert_currency_error_lists_valid_codes():
    with pytest.raises(ValueError, match="Unknown currency 'EUROS'.*PKR, USD, EUR, GBP"):
        ex3.convert_currency(500, "euros", "PKR")


def test_convert_currency_rejects_negative_amount():
    with pytest.raises(ValueError, match="must not be negative"):
        ex3.convert_currency(-1, "USD", "PKR")


def test_apply_discount():
    assert ex3.apply_discount(1000, 10) == 900


@pytest.mark.parametrize("percentage", [-1, 101])
def test_apply_discount_rejects_out_of_range(percentage):
    with pytest.raises(ValueError, match="between 0 and 100"):
        ex3.apply_discount(1000, percentage)


def test_add_tax():
    assert ex3.add_tax(67450, 16) == 78242
    assert ex4.add_tax(50000, 16) == 58000


def test_add_tax_rejects_negative_rate():
    with pytest.raises(ValueError, match="must not be negative"):
        ex3.add_tax(100, -1)
