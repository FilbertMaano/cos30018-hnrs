import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from expression import ExpressionError, calculate


def test_numbers_and_addition():
    assert calculate("4096") == 4096
    assert calculate("12+30") == 42


def test_order_of_operations():
    assert calculate("2+3×4") == 14  # × before +
    assert calculate("(2+3)×4") == 20  # brackets first
    assert calculate("26-3×(17-4)") == -13  # the example from the project brief


def test_decimals_and_negatives():
    assert calculate("7÷2") == 3.5
    assert calculate("-5+2") == -3


def test_invalid_expressions():
    invalid = [
        "3+",  # incomplete
        "(5",  # bracket not closed
        "()",  # empty brackets
        "3××4",  # would be a power in Python
        "3÷÷4",  # would be whole number division in Python
        "4÷0",
    ]
    for text in invalid:
        with pytest.raises(ExpressionError):
            calculate(text)
