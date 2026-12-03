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

from epimodel.ml.features import FEATURE_BASE, historical_rows, scenario_rows
from epimodel.params import (
    DISEASES,
)
from epimodel.paths import DATA
from epimodel.scenarios import FORECAST_YEARS, SCENARIOS

warnings.filterwarnings("ignore")


DISEASE_ENCODE = {dk: i for i, dk in enumerate(DISEASES)}


def build_pooled_data():
    """Build training data pooling all diseases (78 samples)."""
    df = pd.DataFrame([row for dk in DISEASES for row in historical_rows(dk)])
    df.insert(1, "disease_code", df["disease"].map(DISEASE_ENCODE))
    df["log_cases"] = np.log1p(df["reported_cases"])
    cols = [
        "disease",
        "disease_code",
        "disease_uk",
        "year",
        *FEATURE_BASE,
        "war_period",
        "reported_cases",
        "log_cases",
    ]
    return df[cols]


def build_scenario_features_pooled(disease_key, scenario_key):
    """Build feature rows for forecast years (pooled model)."""
    df = pd.DataFrame(scenario_rows(disease_key, scenario_key))
    df.insert(1, "disease_code", DISEASE_ENCODE[disease_key])
    return df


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
    pd.DataFrame([{"model": "pooled_gb_loo", "n": len(y), "R2": r2, "MAE": mae}]).to_csv(
        DATA / "ml_pooled_metrics.csv", index=False
    )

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
