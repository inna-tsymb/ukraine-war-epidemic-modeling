import pandas as pd
import pytest
from golden_support import assert_same_structure


def _df():
    return pd.DataFrame({"disease": ["a", "b"], "year": [2027, 2028], "cases": [1.5, 2.5]})


def test_structure_check_ignores_numeric_values():
    other = _df().assign(cases=[900.0, 0.0])
    assert_same_structure(other, _df())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.drop(columns="cases"),
        lambda d: d.iloc[:1],
        lambda d: d.assign(disease=["a", "c"]),
        lambda d: d.assign(cases=[1.0, float("nan")]),
    ],
)
def test_structure_check_catches_real_breakage(mutate):
    with pytest.raises(AssertionError):
        assert_same_structure(mutate(_df()), _df())
