"""Advanced ML Analysis for War-Related Epidemic Risk in Ukraine

1. Pooled Gradient Boosting (all diseases, 78 samples)
2. SHAP values + summary plot
3. Partial Dependence Plots
4. Linear regression with interactions (baseline comparison)
5. Tornado diagram (sensitivity to each factor)
6. Summary dashboard figure

Author: Кучерова І.Б., ЦГЗ МОЗ України"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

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


DISEASE_ENCODE = {dk: i for i, dk in enumerate(DISEASES)}


def build_pooled_data():
    """Build training data pooling all diseases (78 samples)."""
    rows = []
    for dk in DISEASES:
        disease = DISEASES[dk]
        rf = REPORTING_FRACTION.get(dk, 0.1)
        vax_key = disease["vaccine_key"]
        df = run_simulation(dk, HIST_YEARS, POP_2024, initial_infected=10)
        yearly = df.groupby("year")["new_infections"].sum()

        for y in HIST_YEARS:
            params = compute_effective_params(dk, y)
            disp = DISPLACEMENT.get(y, 0.03)
            wash = WASH_DEFICIT.get(y, 0.02)
            health = HEALTHCARE_DISRUPTION.get(y, 0.02)
            vax_cov = VACCINATION.get(vax_key, {}).get(y, 80) / 100.0 if vax_key else 0.0
            r_eff = params["R_eff"]
            infections = yearly.get(y, 0)
            reported = infections * rf

            if y <= 2019:
                period = 0
            elif y <= 2021:
                period = 1
            elif y == 2022:
                period = 2
            else:
                period = 3

            rows.append(
                {
                    "disease": dk,
                    "disease_code": DISEASE_ENCODE[dk],
                    "disease_uk": disease["name_uk"],
                    "year": y,
                    "displacement": disp,
                    "wash_deficit": wash,
                    "healthcare_disruption": health,
                    "vaccination_coverage": vax_cov,
                    "R_eff": r_eff,
                    "war_period": period,
                    "reported_cases": reported,
                    "log_cases": np.log1p(reported),
                }
            )
    return pd.DataFrame(rows)


def build_scenario_features_pooled(disease_key, scenario_key):
    """Build feature rows for forecast years (pooled model)."""
    disease = DISEASES[disease_key]
    vax_key = disease["vaccine_key"]
    sc = SCENARIOS[scenario_key]
    rows = []
    for y in FORECAST_YEARS:
        disp = sc["displacement"][y]
        wash = sc["wash_deficit"][y]
        health = sc["healthcare_disruption"][y]
        if vax_key and vax_key in VACCINATION:
            base_cov = VACCINATION[vax_key].get(2026, VACCINATION[vax_key].get(2025, 85))
            vax_cov = min(0.99, (base_cov * sc["vaccination_modifier"]) / 100.0)
        else:
            vax_cov = 0.0
        last_r_eff = compute_effective_params(disease_key, 2026)["R_eff"]
        disp_2026 = DISPLACEMENT.get(2026, 0.094)
        wash_2026 = WASH_DEFICIT.get(2026, 0.06)
        scale = (1 + 0.3 * disp + 0.5 * wash) / (1 + 0.3 * disp_2026 + 0.5 * wash_2026)
        r_eff_approx = last_r_eff * scale

        rows.append(
            {
                "disease": disease_key,
                "disease_code": DISEASE_ENCODE[disease_key],
                "year": y,
                "displacement": disp,
                "wash_deficit": wash,
                "healthcare_disruption": health,
                "vaccination_coverage": vax_cov,
                "R_eff": r_eff_approx,
                "war_period": 3,
            }
        )
    return pd.DataFrame(rows)


POOLED_FEATURES = [
    "disease_code",
    "displacement",
    "wash_deficit",
    "healthcare_disruption",
    "vaccination_coverage",
    "R_eff",
    "year",
    "war_period",
]


def train_pooled_model(train_df):
    """Train pooled GB on log-transformed target."""
    X = train_df[POOLED_FEATURES].values
    y = train_df["log_cases"].values

    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        min_samples_leaf=3,
        subsample=0.85,
        random_state=42,
    )
    model.fit(X, y)

    # LOO-CV
    loo = LeaveOneOut()
    cv_preds = np.zeros(len(y))
    for train_idx, test_idx in loo.split(X):
        m = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.08,
            min_samples_leaf=3,
            subsample=0.85,
            random_state=42,
        )
        m.fit(X[train_idx], y[train_idx])
        cv_preds[test_idx] = m.predict(X[test_idx])

    # Metrics on original scale
    y_orig = np.expm1(y)
    pred_orig = np.maximum(np.expm1(cv_preds), 0)
    r2 = r2_score(y_orig, pred_orig)
    mae = mean_absolute_error(y_orig, pred_orig)
    print(f"  Pooled GB (n={len(y)}): R²={r2:.3f}  MAE={mae:.0f}")

    # Per-disease LOO metrics
    for dk in DISEASES:
        mask = train_df["disease"].values == dk
        if mask.sum() > 0:
            r2_d = r2_score(y_orig[mask], pred_orig[mask])
            mae_d = mean_absolute_error(y_orig[mask], pred_orig[mask])
            print(f"    {DISEASES[dk]['name_uk']:15s}  R²={r2_d:.3f}  MAE={mae_d:.0f}")

    return model


def train_linear_model(train_df):
    """Ridge regression with polynomial interactions — can extrapolate."""
    X = train_df[POOLED_FEATURES].values
    y = train_df["log_cases"].values

    # Polynomial features (degree 2 = interactions + squared terms)
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
    X_poly = poly.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_poly)

    model = Ridge(alpha=10.0)
    model.fit(X_scaled, y)

    # LOO-CV
    loo = LeaveOneOut()
    cv_preds = np.zeros(len(y))
    for train_idx, test_idx in loo.split(X_scaled):
        m = Ridge(alpha=10.0)
        m.fit(X_scaled[train_idx], y[train_idx])
        cv_preds[test_idx] = m.predict(X_scaled[test_idx])

    y_orig = np.expm1(y)
    pred_orig = np.maximum(np.expm1(cv_preds), 0)
    r2 = r2_score(y_orig, pred_orig)
    mae = mean_absolute_error(y_orig, pred_orig)
    print(f"  Ridge (poly2, n={len(y)}): R²={r2:.3f}  MAE={mae:.0f}")

    # Scenario forecasts with linear model
    all_preds = []
    for dk in DISEASES:
        for sc_key, sc in SCENARIOS.items():
            feat_df = build_scenario_features_pooled(dk, sc_key)
            X_sc = feat_df[POOLED_FEATURES].values
            X_sc_poly = poly.transform(X_sc)
            X_sc_scaled = scaler.transform(X_sc_poly)
            preds = np.maximum(np.expm1(model.predict(X_sc_scaled)), 0)

            for j, yr in enumerate(FORECAST_YEARS):
                all_preds.append(
                    {
                        "disease": dk,
                        "disease_uk": DISEASES[dk]["name_uk"],
                        "scenario": sc["name_uk"],
                        "scenario_key": sc_key,
                        "year": yr,
                        "ridge_predicted": preds[j],
                    }
                )

    lin_preds = pd.DataFrame(all_preds)
    lin_preds.to_csv(DATA / "ridge_predictions.csv", index=False)
    return model, poly, scaler, lin_preds, r2
