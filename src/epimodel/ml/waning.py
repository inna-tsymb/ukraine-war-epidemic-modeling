"""Sensitivity of the results to the waning-immunity assumption.

Main analysis: immunity lasts 25 years (pertussis, diphtheria) and 5 years (cholera).
Sensitivity analysis: 8, 10 and 3 years (``WANING_SENSITIVITY_YEARS``). Nothing is changed
permanently: the alternative values are applied inside a context manager that always restores
the main-analysis values.
"""

import contextlib
import io
from contextlib import contextmanager

import pandas as pd

from epimodel.ml.classical import build_training_data, train_per_disease_models
from epimodel.ml.forecast import forecast_disease
from epimodel.params import (
    DISEASES,
    POP_2024,
    REPORTING_FRACTION,
    WANING_SENSITIVITY_YEARS,
)
from epimodel.scenarios import FORECAST_YEARS, HIST_YEARS, SCENARIOS
from epimodel.seir import run_simulation


@contextmanager
def waning_years(overrides):
    """Temporarily set ``waning_years`` for some diseases (always restored)."""
    saved = {dk: DISEASES[dk]["waning_years"] for dk in overrides}
    try:
        for dk, years in overrides.items():
            DISEASES[dk]["waning_years"] = years
        yield
    finally:
        for dk, years in saved.items():
            DISEASES[dk]["waning_years"] = years


def _main_years(dk):
    return DISEASES[dk]["waning_years"]


def forecast_table():
    """Total reported cases 2027-2035 per disease and scenario: main vs sensitivity waning."""
    rows = []
    for dk, alt in WANING_SENSITIVITY_YEARS.items():
        for sc_key in SCENARIOS:
            main = forecast_disease(dk, sc_key)
            with waning_years({dk: alt}):
                sens = forecast_disease(dk, sc_key)
            total = lambda df: float(df[df["year"].isin(FORECAST_YEARS)]["reported_cases"].sum())  # noqa: E731
            t_main, t_sens = total(main), total(sens)
            rows.append(
                {
                    "disease": dk,
                    "scenario": sc_key,
                    "waning_years_main": _main_years(dk),
                    "waning_years_sensitivity": alt,
                    "total_reported_main": round(t_main, 1),
                    "total_reported_sensitivity": round(t_sens, 1),
                    "ratio_sensitivity_to_main": round(t_sens / t_main, 2) if t_main > 0 else None,
                }
            )
    return pd.DataFrame(rows)


def history_table():
    """Simulated 2014-2026 reported cases and year-end R_eff: main vs sensitivity waning."""
    rows = []
    for dk, alt in WANING_SENSITIVITY_YEARS.items():
        rf = REPORTING_FRACTION.get(dk, 0.1)

        def run(dk=dk):
            sim = run_simulation(dk, HIST_YEARS, POP_2024, initial_infected=10)
            return (
                sim.groupby("year")["new_infections"].sum() * rf,
                sim.groupby("year")["R_eff"].last(),
            )

        cases_main, reff_main = run()
        with waning_years({dk: alt}):
            cases_sens, reff_sens = run()
        for y in HIST_YEARS:
            rows.append(
                {
                    "disease": dk,
                    "year": y,
                    "reported_main": round(float(cases_main[y]), 1),
                    "reported_sensitivity": round(float(cases_sens[y]), 1),
                    "R_eff_main": round(float(reff_main[y]), 3),
                    "R_eff_sensitivity": round(float(reff_sens[y]), 3),
                }
            )
    return pd.DataFrame(rows)


def _quiet_metrics():
    with contextlib.redirect_stdout(io.StringIO()):
        _, metrics = train_per_disease_models(build_training_data())
    return metrics.set_index("disease")


def ml_table():
    """Per-disease Gradient Boosting leave-one-out fit: main vs sensitivity waning."""
    main = _quiet_metrics()
    with waning_years(WANING_SENSITIVITY_YEARS):
        sens = _quiet_metrics()
    out = pd.DataFrame(
        {
            "R2_LOO_main": main["R2_LOO"],
            "R2_LOO_sensitivity": sens["R2_LOO"],
            "MAE_LOO_main": main["MAE_LOO"],
            "MAE_LOO_sensitivity": sens["MAE_LOO"],
        }
    )
    return out.reset_index()
