import pytest

from epimodel import params
from epimodel.params import DISEASES, POP_2024
from epimodel.seir import calibrate_measles, compute_effective_params, run_simulation


@pytest.mark.parametrize("disease", list(DISEASES))
def test_population_is_conserved_and_nonnegative(disease):
    df = run_simulation(disease, [2020, 2021], POP_2024, initial_infected=10)
    total = df[["S", "E", "I", "R"]].sum(axis=1)
    assert (df[["S", "E", "I", "R"]] >= -1e-6).all().all()
    assert total.max() / total.min() < 1.05  # only slow births/deaths


def test_effective_params_sane():
    p = compute_effective_params("measles", 2022)
    assert p["R_eff"] > 1
    assert 0 <= p["displacement"] <= 1


def test_calibration_does_not_mutate_global_parameters():
    before = dict(params.REPORTING_FRACTION)
    calibrate_measles()
    assert params.REPORTING_FRACTION == before
