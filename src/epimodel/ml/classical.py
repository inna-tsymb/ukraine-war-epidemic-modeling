"""Classical ML Forecasting for War-Related Epidemic Risk in Ukraine

Gradient Boosting model trained on SEIR simulation outputs (2014-2026)
to predict reported disease cases from infrastructure destruction features.

Complements the mechanistic SEIR model with a data-driven approach:
  - Feature importance: quantifies relative impact of each war factor
  - ML vs SEIR comparison: cross-validates both approaches
  - Scenario projections: 2027-2035 under baseline/ceasefire/escalation

Features: displacement, WASH deficit, healthcare disruption,
          vaccination coverage, effective R₀, year trend
Target:   annual reported cases per disease

Author: Кучерова І.Б., ЦГЗ МОЗ України"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut

from epimodel.ml.features import FEATURE_COLS
from epimodel.params import (
    DISEASES,
    DISPLACEMENT,
    HEALTHCARE_DISRUPTION,
    POP_2024,
    REPORTING_FRACTION,
    VACCINATION,
    WASH_DEFICIT,
)
from epimodel.paths import DATA
from epimodel.scenarios import FORECAST_YEARS, HIST_YEARS, SCENARIOS
from epimodel.seir import compute_effective_params, run_simulation

warnings.filterwarnings("ignore")


def build_training_data():
    """
    Extract features and targets from SEIR historical simulations (2014-2026).
    Each row = one disease × one year.
    """
    rows = []

    for dk in DISEASES:
        disease = DISEASES[dk]
        rf = REPORTING_FRACTION.get(dk, 0.1)
        vax_key = disease["vaccine_key"]

        # Run historical simulation
        df = run_simulation(dk, HIST_YEARS, POP_2024, initial_infected=10)
        yearly = df.groupby("year")["new_infections"].sum()

        for y in HIST_YEARS:
            params = compute_effective_params(dk, y)

            # Features
            disp = DISPLACEMENT.get(y, 0.03)
            wash = WASH_DEFICIT.get(y, 0.02)
            health = HEALTHCARE_DISRUPTION.get(y, 0.02)
            vax_cov = VACCINATION.get(vax_key, {}).get(y, 80) / 100.0 if vax_key else 0.0
            r_eff = params["R_eff"]

            # Target
            infections = yearly.get(y, 0)
            reported = infections * rf

            # War period indicator
            if y < 2014:
                period = 0
            elif y <= 2019:
                period = 0  # pre-war/Donbas
            elif y <= 2021:
                period = 1  # COVID
            elif y == 2022:
                period = 2  # invasion
            else:
                period = 3  # ongoing war

            rows.append(
                {
                    "disease": dk,
                    "disease_uk": disease["name_uk"],
                    "year": y,
                    "displacement": disp,
                    "wash_deficit": wash,
                    "healthcare_disruption": health,
                    "vaccination_coverage": vax_cov,
                    "R_eff": r_eff,
                    "war_period": period,
                    "reported_cases": reported,
                    "total_infections": infections,
                }
            )

    return pd.DataFrame(rows)


def build_scenario_features(disease_key, scenario_key):
    """Build feature rows for forecast years under a given scenario."""
    disease = DISEASES[disease_key]
    vax_key = disease["vaccine_key"]
    sc = SCENARIOS[scenario_key]
    rows = []

    for y in FORECAST_YEARS:
        disp = sc["displacement"][y]
        wash = sc["wash_deficit"][y]
        health = sc["healthcare_disruption"][y]

        # Vaccination: apply modifier to last known coverage
        if vax_key and vax_key in VACCINATION:
            base_cov = VACCINATION[vax_key].get(2026, VACCINATION[vax_key].get(2025, 85))
            vax_cov = min(0.99, (base_cov * sc["vaccination_modifier"]) / 100.0)
        else:
            vax_cov = 0.0

        # Approximate R_eff for forecast (use compute_effective_params with patched globals)
        # Simplified: scale from last known R_eff by relative change in modifiers
        last_r_eff = compute_effective_params(disease_key, 2026)["R_eff"]
        # Scale R_eff by displacement/WASH/healthcare changes relative to 2026
        disp_2026 = DISPLACEMENT.get(2026, 0.094)
        wash_2026 = WASH_DEFICIT.get(2026, 0.06)
        scale = (1 + 0.3 * disp + 0.5 * wash) / (1 + 0.3 * disp_2026 + 0.5 * wash_2026)
        r_eff_approx = last_r_eff * scale

        rows.append(
            {
                "disease": disease_key,
                "year": y,
                "displacement": disp,
                "wash_deficit": wash,
                "healthcare_disruption": health,
                "vaccination_coverage": vax_cov,
                "R_eff": r_eff_approx,
                "war_period": 3,  # all forecast = war period
            }
        )

    return pd.DataFrame(rows)


def train_per_disease_models(train_df):
    """Train one Gradient Boosting model per disease."""
    models = {}
    metrics = []

    for dk in DISEASES:
        disease_data = train_df[train_df["disease"] == dk].copy()
        X = disease_data[FEATURE_COLS].values
        y = disease_data["reported_cases"].values

        # Gradient Boosting with conservative hyperparameters (small dataset)
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42,
        )
        model.fit(X, y)

        # Leave-One-Out CV (appropriate for n=13)
        loo = LeaveOneOut()
        cv_preds = np.zeros(len(y))
        for train_idx, test_idx in loo.split(X):
            m = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                min_samples_leaf=2,
                subsample=0.8,
                random_state=42,
            )
            m.fit(X[train_idx], y[train_idx])
            cv_preds[test_idx] = m.predict(X[test_idx])

        cv_preds = np.maximum(cv_preds, 0)  # non-negative
        mae = mean_absolute_error(y, cv_preds)
        r2 = r2_score(y, cv_preds)

        models[dk] = model
        metrics.append(
            {
                "disease": dk,
                "disease_uk": DISEASES[dk]["name_uk"],
                "n_samples": len(y),
                "MAE_LOO": round(mae, 1),
                "R2_LOO": round(r2, 3),
                "mean_cases": round(np.mean(y), 1),
                "MAPE_LOO": round(100 * mae / max(np.mean(y), 1), 1),
            }
        )

        print(
            f"  {DISEASES[dk]['name_uk']:15s}  R²={r2:.3f}  MAE={mae:.0f}  "
            f"MAPE={100 * mae / max(np.mean(y), 1):.0f}%"
        )

    return models, pd.DataFrame(metrics)


def ml_forecast_scenarios(models, train_df):
    """Generate ML-based forecasts for 2027-2035 under 3 scenarios."""
    all_predictions = []

    for dk in DISEASES:
        for sc_key, sc in SCENARIOS.items():
            feat_df = build_scenario_features(dk, sc_key)
            X_pred = feat_df[FEATURE_COLS].values
            preds = models[dk].predict(X_pred)
            preds = np.maximum(preds, 0)  # non-negative

            for j, y in enumerate(FORECAST_YEARS):
                all_predictions.append(
                    {
                        "disease": dk,
                        "disease_uk": DISEASES[dk]["name_uk"],
                        "scenario": sc["name_uk"],
                        "scenario_key": sc_key,
                        "year": y,
                        "ml_predicted_cases": preds[j],
                    }
                )

    return pd.DataFrame(all_predictions)


def generate_ml_summary(ml_preds):
    """Summary table of ML forecasts by disease and scenario."""
    rows = []
    for dk in DISEASES:
        d = DISEASES[dk]
        for sc_key, sc in SCENARIOS.items():
            sc_data = ml_preds[(ml_preds["disease"] == dk) & (ml_preds["scenario_key"] == sc_key)]
            total = sc_data["ml_predicted_cases"].sum()
            peak_year = sc_data.loc[sc_data["ml_predicted_cases"].idxmax(), "year"]
            peak_cases = sc_data["ml_predicted_cases"].max()

            rows.append(
                {
                    "Disease_uk": d["name_uk"],
                    "Scenario": sc["name_uk"],
                    "ML_total_2027_2035": int(total),
                    "ML_peak_year": int(peak_year),
                    "ML_peak_cases": int(peak_cases),
                    "Est_deaths_disrupted": int(total * d["cfr_disrupted"]),
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "ml_forecast_summary.csv", index=False)
    return summary
