import pytest
from day28.validation import validate_financial_inputs


def test_valid_aggregates():
    result = validate_financial_inputs(50000, 30000, 10000)
    assert result["remaining"] == 20000
    assert result["savings_rate_percent"] == 40.0


@pytest.mark.parametrize("values", [
    (0, 0, 0), (-1, 0, 0), (500, 600, 0), (500, 100, 600),
    (float("nan"), 1, 0), (float("inf"), 1, 0), (True, 1, 0),
])
def test_invalid_inputs(values):
    with pytest.raises(ValueError):
        validate_financial_inputs(*values)
