class ExpressionError(ValueError):
    """The expression is invalid, such as 3+ or (5."""


ALLOWED = set("0123456789()+-*/")


def calculate(text):
    """Evaluate an arithmetic expression such as 26-3×(17-4)."""
    # convert the symbols to Python operators
    text = text.replace("×", "*").replace("÷", "/")

    # only allow digits, brackets and the four operators
    if not set(text) <= ALLOWED:
        raise ExpressionError("not a valid expression")
    # block ** (power) and // (whole number division)
    if "**" in text or "//" in text:
        raise ExpressionError("not a valid expression")

    try:
        value = eval(text)
        # return a whole number when possible
        return int(value) if value == int(value) else value
    except (SyntaxError, TypeError):  # such as 3+ or ()
        raise ExpressionError("not a valid expression")
    except ZeroDivisionError:
        raise ExpressionError("division by zero")
