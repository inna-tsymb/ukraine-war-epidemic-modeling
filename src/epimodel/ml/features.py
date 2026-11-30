"""Feature construction shared by the per-disease and pooled ML models."""

from epimodel.params import (
    DISEASES,
    DISPLACEMENT,
    HEALTHCARE_DISRUPTION,
    POP_2024,
    REPORTING_FRACTION,
    VACCINATION,
    WASH_DEFICIT,
)
from epimodel.scenarios import FORECAST_YEARS, HIST_YEARS, SCENARIOS
from epimodel.seir import compute_effective_params, run_simulation

FEATURE_COLS = [
    "displacement",
    "wash_deficit",
    "healthcare_disruption",
    "vaccination_coverage",
    "R_eff",
    "year",
    "war_period",
]

FEATURE_BASE = [
    "displacement",
    "wash_deficit",
    "healthcare_disruption",
    "vaccination_coverage",
    "R_eff",
]


def war_period(year):
    """0 pre-war/Donbas (<=2019), 1 COVID (2020-21), 2 invasion (2022), 3 ongoing war."""
    if year <= 2019:
        return 0
    if year <= 2021:
        return 1
    if year == 2022:
        return 2
    return 3


def historical_rows(disease_key):
    """One dict per historical year with SEIR-derived features and targets."""
    disease = DISEASES[disease_key]
    rf = REPORTING_FRACTION.get(disease_key, 0.1)
    vax_key = disease["vaccine_key"]

    df = run_simulation(disease_key, HIST_YEARS, POP_2024, initial_infected=10)
    yearly = df.groupby("year")["new_infections"].sum()

    rows = []
    for y in HIST_YEARS:
        infections = yearly.get(y, 0)
        rows.append(
            {
                "disease": disease_key,
                "disease_uk": disease["name_uk"],
                "year": y,
                "displacement": DISPLACEMENT.get(y, 0.03),
                "wash_deficit": WASH_DEFICIT.get(y, 0.02),
                "healthcare_disruption": HEALTHCARE_DISRUPTION.get(y, 0.02),
                "vaccination_coverage": (
                    VACCINATION.get(vax_key, {}).get(y, 80) / 100.0 if vax_key else 0.0
                ),
                "R_eff": compute_effective_params(disease_key, y)["R_eff"],
                "war_period": war_period(y),
                "reported_cases": infections * rf,
                "total_infections": infections,
            }
        )
    return rows


def scenario_rows(disease_key, scenario_key):
    """One dict per forecast year for a scenario (same features, no targets)."""
    vax_key = DISEASES[disease_key]["vaccine_key"]
    sc = SCENARIOS[scenario_key]

    # R_eff for forecast years: scale the last known R_eff by the relative change in
    # displacement and WASH deficit versus 2026 (a simplification, not a re-simulation).
    last_r_eff = compute_effective_params(disease_key, 2026)["R_eff"]
    disp_2026 = DISPLACEMENT.get(2026, 0.094)
    wash_2026 = WASH_DEFICIT.get(2026, 0.06)

    rows = []
    for y in FORECAST_YEARS:
        disp = sc["displacement"][y]
        wash = sc["wash_deficit"][y]

        # Vaccination: apply the scenario modifier to the last known coverage
        if vax_key and vax_key in VACCINATION:
            base_cov = VACCINATION[vax_key].get(2026, VACCINATION[vax_key].get(2025, 85))
            vax_cov = min(0.99, (base_cov * sc["vaccination_modifier"]) / 100.0)
        else:
            vax_cov = 0.0

        scale = (1 + 0.3 * disp + 0.5 * wash) / (1 + 0.3 * disp_2026 + 0.5 * wash_2026)
        rows.append(
            {
                "disease": disease_key,
                "year": y,
                "displacement": disp,
                "wash_deficit": wash,
                "healthcare_disruption": sc["healthcare_disruption"][y],
                "vaccination_coverage": vax_cov,
                "R_eff": last_r_eff * scale,
                "war_period": 3,  # all forecast years are war period
            }
        )
    return rows
