"""Scenario-Based Epidemic Forecasting for Ukraine (2027-2035)

Extends SEIR model with scenario projections + Monte Carlo ensemble
to project outbreak risks under different war scenarios.

Diseases: measles, hepatitis A, pertussis, diphtheria, cholera, polio
Scenarios:
  - Baseline (war continues at current intensity)
  - Ceasefire (gradual infrastructure recovery)
  - Escalation (worsening displacement + WASH)
  - Combined epidemics (co-circulation risk)

Author: Кучерова І.Б., ЦГЗ МОЗ України"""

import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd

from epimodel.params import (
    DISEASES,
    DISPLACEMENT,
    HEALTHCARE_DISRUPTION,
    INITIAL_IMMUNITY,
    POP_2024,
    REPORTING_FRACTION,
    VACCINATION,
    WASH_DEFICIT,
)
from epimodel.paths import DATA
from epimodel.scenarios import FORECAST_YEARS, SCENARIOS
from epimodel.seir import compute_effective_params, run_simulation

warnings.filterwarnings("ignore")


def extend_time_series(base_dict, scenario_dict, forecast_years):
    """Merge historical data with scenario projections."""
    merged = dict(base_dict)
    merged.update(scenario_dict)
    return merged


@contextmanager
def _scenario_drivers(disease_key, scenario):
    """Temporarily extend the module-level driver tables with scenario values.

    run_simulation reads DISPLACEMENT/HEALTHCARE_DISRUPTION/WASH_DEFICIT/VACCINATION
    directly, so they are patched in place and always restored, even on error.
    """
    tables = [DISPLACEMENT, HEALTHCARE_DISRUPTION, WASH_DEFICIT]
    saved = [dict(t) for t in tables]
    vax_key = DISEASES[disease_key]["vaccine_key"]
    patch_vax = bool(vax_key and vax_key in VACCINATION)
    saved_vax = dict(VACCINATION[vax_key]) if patch_vax else None
    try:
        DISPLACEMENT.update(scenario["displacement"])
        HEALTHCARE_DISRUPTION.update(scenario["healthcare_disruption"])
        WASH_DEFICIT.update(scenario["wash_deficit"])
        if patch_vax:
            mod = scenario["vaccination_modifier"]
            for y in FORECAST_YEARS:
                base_cov = VACCINATION[vax_key].get(2026, VACCINATION[vax_key].get(2025, 85))
                VACCINATION[vax_key][y] = min(99, int(base_cov * mod))
        yield
    finally:
        for t, s in zip(tables, saved):
            t.clear()
            t.update(s)
        if patch_vax:
            VACCINATION[vax_key].clear()
            VACCINATION[vax_key].update(saved_vax)


def forecast_disease(disease_key, scenario_key="baseline"):
    """
    Run SEIR forecast for 2014-2035 under a given scenario.
    Historical period (2014-2026) uses actual data.
    Forecast period (2027-2035) uses scenario projections.
    """
    scenario = SCENARIOS[scenario_key]

    with _scenario_drivers(disease_key, scenario):
        all_years = list(range(2014, 2036))
        df = run_simulation(disease_key, all_years, POP_2024, initial_infected=10)

    # Add reporting-adjusted cases
    rf = REPORTING_FRACTION.get(disease_key, 0.1)
    df["reported_cases"] = df["new_infections"] * rf

    return df


def ensemble_forecast(disease_key, scenario_key="baseline", n_samples=50):
    """
    Monte Carlo ensemble: perturb R₀ ±20% within a SINGLE scenario
    to generate prediction intervals reflecting parameter uncertainty.
    """
    disease = DISEASES[disease_key]
    base_R0 = disease["R0"]
    rng = np.random.default_rng(42)

    yearly_cases = {y: [] for y in FORECAST_YEARS}

    for _ in range(n_samples):
        # Perturb R₀ ±20%
        disease["R0"] = base_R0 * rng.uniform(0.8, 1.2)

        df = forecast_disease(disease_key, scenario_key)
        for y in FORECAST_YEARS:
            yr_data = df[df["year"] == y]
            if len(yr_data) > 0:
                yearly_cases[y].append(yr_data["reported_cases"].sum())

    # Restore
    disease["R0"] = base_R0

    # Compute percentiles
    stats = {}
    for y in FORECAST_YEARS:
        vals = np.array(yearly_cases[y])
        if len(vals) > 0:
            stats[y] = {
                "median": np.median(vals),
                "p10": np.percentile(vals, 10),
                "p25": np.percentile(vals, 25),
                "p75": np.percentile(vals, 75),
                "p90": np.percentile(vals, 90),
            }
    return stats


def compute_combined_risk():
    """
    Assess co-circulation risk: probability that multiple diseases
    exceed epidemic threshold simultaneously.

    Uses R_eff > 1 as epidemic threshold.
    """
    diseases = list(DISEASES.keys())
    results = []

    for sc_key, sc in SCENARIOS.items():
        # Temporarily patch
        orig_displ = dict(DISPLACEMENT)
        orig_health = dict(HEALTHCARE_DISRUPTION)
        orig_wash = dict(WASH_DEFICIT)
        DISPLACEMENT.update(sc["displacement"])
        HEALTHCARE_DISRUPTION.update(sc["healthcare_disruption"])
        WASH_DEFICIT.update(sc["wash_deficit"])

        for y in FORECAST_YEARS:
            above_threshold = []
            r_effs = {}
            for dk in diseases:
                params = compute_effective_params(dk, y)
                # True R_eff depends on susceptible fraction
                # Approximate: use initial immunity
                imm = INITIAL_IMMUNITY[dk]
                true_reff = params["R_eff"] * (1 - imm)
                r_effs[dk] = round(true_reff, 2)
                if true_reff > 1.0:
                    above_threshold.append(dk)

            results.append(
                {
                    "scenario": sc["name"],
                    "year": y,
                    "n_above_threshold": len(above_threshold),
                    "diseases_above": ", ".join(above_threshold) if above_threshold else "none",
                    **{f"R_eff_{dk}": r_effs[dk] for dk in diseases},
                }
            )

        # Restore
        DISPLACEMENT.clear()
        DISPLACEMENT.update(orig_displ)
        HEALTHCARE_DISRUPTION.clear()
        HEALTHCARE_DISRUPTION.update(orig_health)
        WASH_DEFICIT.clear()
        WASH_DEFICIT.update(orig_wash)

    return pd.DataFrame(results)


def generate_forecast_summary():
    """Generate summary table of cumulative forecasted cases by scenario."""
    rows = []
    for dk in DISEASES:
        d = DISEASES[dk]
        for sc_key, sc in SCENARIOS.items():
            df = forecast_disease(dk, sc_key)
            forecast_df = df[df["year"].isin(FORECAST_YEARS)]
            total_reported = forecast_df["reported_cases"].sum()
            total_infections = forecast_df["new_infections"].sum()
            peak_year_data = forecast_df.groupby("year")["reported_cases"].sum()
            peak_year = peak_year_data.idxmax() if len(peak_year_data) > 0 else None
            peak_cases = peak_year_data.max() if len(peak_year_data) > 0 else 0

            rows.append(
                {
                    "Disease": d["name"],
                    "Disease_uk": d["name_uk"],
                    "Scenario": sc["name_uk"],
                    "Total_infections_2027_2035": int(total_infections),
                    "Total_reported_2027_2035": int(total_reported),
                    "Peak_year": peak_year,
                    "Peak_reported_cases": int(peak_cases),
                    "CFR_baseline": d["cfr"],
                    "Est_deaths_baseline": int(total_reported * d["cfr"]),
                    "Est_deaths_disrupted": int(total_reported * d["cfr_disrupted"]),
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "forecast_summary.csv", index=False)
    print(f"  ✓ {DATA / 'forecast_summary.csv'}")
    return summary
