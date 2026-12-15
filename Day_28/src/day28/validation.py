import math


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return value


def validate_financial_inputs(income, expenses, savings_goal=0):
    """Validate aggregate numeric values only; no transaction-level PII is accepted."""
    income = _number("income", income)
    expenses = _number("expenses", expenses)
    savings_goal = _number("savings_goal", savings_goal)
    if income <= 0:
        raise ValueError("income must be greater than zero.")
    if expenses > income:
        raise ValueError("expenses cannot exceed income for this demo.")
    if savings_goal > income:
        raise ValueError("savings_goal cannot exceed income.")
    return {
        "income": round(income, 2),
        "expenses": round(expenses, 2),
        "savings_goal": round(savings_goal, 2),
        "remaining": round(income - expenses, 2),
        "savings_rate_percent": round((income - expenses) / income * 100, 2),
    }
