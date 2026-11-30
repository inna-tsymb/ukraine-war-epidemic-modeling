import copy

import pytest

from epimodel import params, scenarios
from epimodel.ml import advanced, classical, forecast


def _snapshot():
    return copy.deepcopy(
        (params.DISPLACEMENT, params.HEALTHCARE_DISRUPTION, params.WASH_DEFICIT, params.VACCINATION)
    )


@pytest.mark.parametrize("scenario", list(scenarios.SCENARIOS))
def test_forecast_restores_driver_tables(scenario):
    before = _snapshot()
    df = forecast.forecast_disease("measles", scenario)
    assert df["year"].max() == 2035
    assert _snapshot() == before


def test_driver_tables_restored_on_error():
    before = _snapshot()
    with pytest.raises(RuntimeError):
        with forecast._scenario_drivers("measles", scenarios.SCENARIOS["escalation"]):
            raise RuntimeError
    assert _snapshot() == before


def test_scenarios_defined_once():
    assert classical.SCENARIOS is advanced.SCENARIOS is forecast.SCENARIOS is scenarios.SCENARIOS
