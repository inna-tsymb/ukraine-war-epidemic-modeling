import pytest

from epimodel.ml import waning
from epimodel.ml.forecast import forecast_disease
from epimodel.params import DISEASES, WANING_SENSITIVITY_YEARS
from epimodel.scenarios import FORECAST_YEARS


def _total(df):
    return df[df["year"].isin(FORECAST_YEARS)]["reported_cases"].sum()


def test_main_analysis_keeps_the_original_waning_values():
    assert {dk: DISEASES[dk]["waning_years"] for dk in WANING_SENSITIVITY_YEARS} == {
        "pertussis": 25,
        "diphtheria": 25,
        "cholera": 5,
    }


def test_override_is_applied_and_always_restored():
    before = DISEASES["pertussis"]["waning_years"]
    with waning.waning_years({"pertussis": 8}):
        assert DISEASES["pertussis"]["waning_years"] == 8
    assert DISEASES["pertussis"]["waning_years"] == before
    with pytest.raises(RuntimeError):
        with waning.waning_years({"pertussis": 8}):
            raise RuntimeError
    assert DISEASES["pertussis"]["waning_years"] == before


@pytest.mark.parametrize("disease", ["pertussis", "diphtheria"])
def test_faster_waning_gives_at_least_10x_more_cases(disease):
    main = _total(forecast_disease(disease, "baseline"))
    with waning.waning_years({disease: WANING_SENSITIVITY_YEARS[disease]}):
        sens = _total(forecast_disease(disease, "baseline"))
    assert sens > 10 * main
    assert _total(forecast_disease(disease, "baseline")) == main  # restored afterwards


def test_forecast_table_shape():
    table = waning.forecast_table()
    assert len(table) == 3 * 3  # three diseases x three scenarios
    assert set(table["scenario"]) == {"baseline", "ceasefire", "escalation"}
