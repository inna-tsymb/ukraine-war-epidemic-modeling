#!/usr/bin/env python3
"""
Advanced ML Analysis for War-Related Epidemic Risk in Ukraine

1. Pooled Gradient Boosting (all diseases, 78 samples)
2. SHAP values + summary plot
3. Partial Dependence Plots
4. Linear regression with interactions (baseline comparison)
5. Tornado diagram (sensitivity to each factor)
6. Summary dashboard figure

Author: Кучерова І.Б., ЦГЗ МОЗ України
"""

import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import PartialDependenceDisplay

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("⚠ shap not installed. Run: pip install shap")

sys.path.insert(0, str(Path(__file__).parent))
try:
    from seir_model import (
        DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
        WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
        run_simulation, compute_effective_params
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent / "scripts"))
    from seir_model import (
        DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
        WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
        run_simulation, compute_effective_params
    )

OUT = Path(__file__).parent.parent / "outputs"
DATA = Path(__file__).parent.parent / "data"
# Fallback if run from project root
if not (Path(__file__).parent.parent / "scripts").exists():
    OUT = Path(__file__).parent / "outputs"
    DATA = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

HIST_YEARS = list(range(2014, 2027))
FORECAST_YEARS = list(range(2027, 2036))

FEATURE_COLS = ["displacement", "wash_deficit", "healthcare_disruption",
                "vaccination_coverage", "R_eff", "year", "war_period"]

FEATURE_LABELS_UK = {
    "displacement": "Переміщення\nнаселення",
    "wash_deficit": "Дефіцит\nWASH",
    "healthcare_disruption": "Руйнування\nохорони здоров'я",
    "vaccination_coverage": "Охоплення\nвакцинацією",
    "R_eff": "Ефективне\nR₀",
    "year": "Рік\n(тренд)",
    "war_period": "Період\nвійни",
}

FEATURE_LABELS_UK_SHORT = {
    "displacement": "Переміщення населення",
    "wash_deficit": "Дефіцит WASH",
    "healthcare_disruption": "Руйнування ОЗ",
    "vaccination_coverage": "Охоплення вакцинацією",
    "R_eff": "Ефективне R₀",
    "year": "Рік (тренд)",
    "war_period": "Період війни",
}

DISEASE_ENCODE = {dk: i for i, dk in enumerate(DISEASES)}

SCENARIOS = {
    "baseline": {
        "name_uk": "Базовий (війна продовжується)",
        "color": "#E53935",
        "displacement": {y: 0.08 - 0.003 * (y - 2027) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: 0.08 + 0.005 * (y - 2027) for y in FORECAST_YEARS},
        "wash_deficit": {y: 0.06 for y in FORECAST_YEARS},
        "vaccination_modifier": 1.0,
    },
    "ceasefire": {
        "name_uk": "Припинення вогню + відновлення",
        "color": "#43A047",
        "displacement": {y: max(0.02, 0.08 - 0.01 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: max(0.02, 0.08 - 0.008 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: max(0.02, 0.06 - 0.005 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 1.15,
    },
    "escalation": {
        "name_uk": "Ескалація",
        "color": "#B71C1C",
        "displacement": {y: min(0.20, 0.10 + 0.012 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: min(0.25, 0.10 + 0.015 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: min(0.30, 0.08 + 0.025 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 0.80,
    },
}


# ══════════════════════════════════════════════════════════════
# A. BUILD POOLED TRAINING DATA
# ══════════════════════════════════════════════════════════════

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

            rows.append({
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
            })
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

        rows.append({
            "disease": disease_key,
            "disease_code": DISEASE_ENCODE[disease_key],
            "year": y,
            "displacement": disp,
            "wash_deficit": wash,
            "healthcare_disruption": health,
            "vaccination_coverage": vax_cov,
            "R_eff": r_eff_approx,
            "war_period": 3,
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════
# B. POOLED GRADIENT BOOSTING + LOO-CV
# ══════════════════════════════════════════════════════════════

POOLED_FEATURES = ["disease_code", "displacement", "wash_deficit",
                   "healthcare_disruption", "vaccination_coverage",
                   "R_eff", "year", "war_period"]

POOLED_FEATURE_LABELS = {
    "disease_code": "Хвороба",
    "displacement": "Переміщення населення",
    "wash_deficit": "Дефіцит WASH",
    "healthcare_disruption": "Руйнування ОЗ",
    "vaccination_coverage": "Охоплення вакцинацією",
    "R_eff": "Ефективне R₀",
    "year": "Рік (тренд)",
    "war_period": "Період війни",
}


def train_pooled_model(train_df):
    """Train pooled GB on log-transformed target."""
    X = train_df[POOLED_FEATURES].values
    y = train_df["log_cases"].values

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        min_samples_leaf=3, subsample=0.85, random_state=42,
    )
    model.fit(X, y)

    # LOO-CV
    loo = LeaveOneOut()
    cv_preds = np.zeros(len(y))
    for train_idx, test_idx in loo.split(X):
        m = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.08,
            min_samples_leaf=3, subsample=0.85, random_state=42,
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


# ══════════════════════════════════════════════════════════════
# C. SHAP VALUES
# ══════════════════════════════════════════════════════════════

def plot_shap_analysis(model, train_df):
    """SHAP summary plot — direction + magnitude of feature impact."""
    if not HAS_SHAP:
        print("  ⚠ Skipping SHAP (not installed)")
        return

    X = train_df[POOLED_FEATURES]
    X_display = X.copy()
    X_display.columns = [POOLED_FEATURE_LABELS.get(c, c) for c in POOLED_FEATURES]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Summary plot (beeswarm)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_display, show=False, plot_size=None)
    plt.title("SHAP: вплив факторів на log(захворюваність)\n"
              "(Gradient Boosting, pooled model, n=78)", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'shap_summary.png'}")

    # Bar plot (mean |SHAP|)
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.summary_plot(shap_values, X_display, plot_type="bar", show=False, plot_size=None)
    plt.title("SHAP: середня абсолютна важливість факторів\n"
              "(Gradient Boosting, pooled model)", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'shap_importance_bar.png'}")

    # Per-disease SHAP (grouped)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    for i, dk in enumerate(DISEASES):
        ax = axes[i]
        mask = train_df["disease"].values == dk
        if mask.sum() == 0:
            continue
        shap_d = shap_values[mask]
        X_d = X_display[mask]

        # Remove disease_code feature for per-disease plot
        dc_idx = list(X_display.columns).index("Хвороба")
        feat_idx = [j for j in range(len(POOLED_FEATURES)) if j != dc_idx]
        shap_d_filtered = shap_d[:, feat_idx]
        X_d_filtered = X_d.iloc[:, feat_idx]

        plt.sca(ax)
        shap.summary_plot(shap_d_filtered, X_d_filtered,
                          plot_type="bar", show=False, plot_size=None,
                          max_display=7)
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)
        ax.tick_params(labelsize=8)

    for j in range(len(DISEASES), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("SHAP: важливість факторів за хворобою", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "shap_per_disease.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'shap_per_disease.png'}")

    # Save SHAP values
    shap_df = pd.DataFrame(shap_values, columns=[POOLED_FEATURE_LABELS.get(c, c) for c in POOLED_FEATURES])
    shap_df["disease"] = train_df["disease"].values
    shap_df["year"] = train_df["year"].values
    shap_df.to_csv(DATA / "shap_values.csv", index=False)
    print(f"  ✓ {DATA / 'shap_values.csv'}")


# ══════════════════════════════════════════════════════════════
# D. PARTIAL DEPENDENCE PLOTS
# ══════════════════════════════════════════════════════════════

def plot_partial_dependence(model, train_df):
    """PDP: how each infrastructure factor affects incidence."""
    X = train_df[POOLED_FEATURES]

    infra_features = ["displacement", "wash_deficit", "healthcare_disruption",
                      "vaccination_coverage"]
    infra_indices = [POOLED_FEATURES.index(f) for f in infra_features]
    infra_labels = [POOLED_FEATURE_LABELS[f] for f in infra_features]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    for i, (feat_idx, feat_name, label) in enumerate(zip(infra_indices, infra_features, infra_labels)):
        ax = axes[i]
        # Manual PDP
        x_range = np.linspace(X.iloc[:, feat_idx].min(), X.iloc[:, feat_idx].max(), 50)
        pdp_values = []
        for val in x_range:
            X_copy = X.copy()
            X_copy.iloc[:, feat_idx] = val
            preds = model.predict(X_copy.values)
            pdp_values.append(np.expm1(preds).mean())

        ax.plot(x_range, pdp_values, color="#1976D2", linewidth=2)
        ax.fill_between(x_range, pdp_values, alpha=0.1, color="#1976D2")
        ax.set_xlabel(label, fontsize=10)
        if i == 0:
            ax.set_ylabel("Середня прогнозована\nзахворюваність", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

        # Mark current war-level
        if feat_name == "displacement":
            ax.axvline(x=0.094, color="red", linestyle="--", alpha=0.5)
            ax.text(0.096, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")
        elif feat_name == "wash_deficit":
            ax.axvline(x=0.06, color="red", linestyle="--", alpha=0.5)
            ax.text(0.062, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")
        elif feat_name == "healthcare_disruption":
            ax.axvline(x=0.08, color="red", linestyle="--", alpha=0.5)
            ax.text(0.082, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")
        elif feat_name == "vaccination_coverage":
            ax.axvline(x=0.85, color="red", linestyle="--", alpha=0.5)
            ax.text(0.86, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")

    plt.suptitle("Partial Dependence: вплив факторів руйнування інфраструктури на захворюваність\n"
                 "(Gradient Boosting, pooled model | червона лінія = рівень 2026 р.)",
                 fontsize=12, y=1.05)
    plt.tight_layout()
    plt.savefig(OUT / "partial_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'partial_dependence.png'}")

    # 2D PDP: displacement × WASH interaction
    fig, ax = plt.subplots(figsize=(8, 6))
    disp_range = np.linspace(0.02, 0.20, 30)
    wash_range = np.linspace(0.02, 0.30, 30)
    disp_grid, wash_grid = np.meshgrid(disp_range, wash_range)

    disp_idx = POOLED_FEATURES.index("displacement")
    wash_idx = POOLED_FEATURES.index("wash_deficit")

    pdp_2d = np.zeros_like(disp_grid)
    for i in range(len(disp_range)):
        for j in range(len(wash_range)):
            X_copy = X.copy()
            X_copy.iloc[:, disp_idx] = disp_range[i]
            X_copy.iloc[:, wash_idx] = wash_range[j]
            pdp_2d[j, i] = np.expm1(model.predict(X_copy.values)).mean()

    im = ax.contourf(disp_grid, wash_grid, pdp_2d, levels=20, cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Середня прогнозована захворюваність")
    ax.set_xlabel("Переміщення населення (частка)")
    ax.set_ylabel("Дефіцит WASH (частка)")
    ax.set_title("2D Partial Dependence:\nвзаємодія переміщення × WASH дефіцит")
    ax.plot(0.094, 0.06, "w*", markersize=15, markeredgecolor="black", label="2026")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "partial_dependence_2d.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'partial_dependence_2d.png'}")


# ══════════════════════════════════════════════════════════════
# E. LINEAR REGRESSION WITH INTERACTIONS
# ══════════════════════════════════════════════════════════════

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
                all_preds.append({
                    "disease": dk,
                    "disease_uk": DISEASES[dk]["name_uk"],
                    "scenario": sc["name_uk"],
                    "scenario_key": sc_key,
                    "year": yr,
                    "ridge_predicted": preds[j],
                })

    lin_preds = pd.DataFrame(all_preds)
    lin_preds.to_csv(DATA / "ridge_predictions.csv", index=False)
    return model, poly, scaler, lin_preds, r2


# ══════════════════════════════════════════════════════════════
# F. TORNADO DIAGRAM
# ══════════════════════════════════════════════════════════════

def plot_tornado(model, train_df):
    """Tornado: sensitivity of predicted incidence to ±1 SD change in each factor."""
    X = train_df[POOLED_FEATURES]
    baseline_pred = np.expm1(model.predict(X.values)).mean()

    factors = ["displacement", "wash_deficit", "healthcare_disruption",
               "vaccination_coverage"]
    labels = [POOLED_FEATURE_LABELS[f] for f in factors]

    deltas_up = []
    deltas_down = []

    for f in factors:
        idx = POOLED_FEATURES.index(f)
        sd = X.iloc[:, idx].std()

        # +1 SD
        X_up = X.copy()
        X_up.iloc[:, idx] = X_up.iloc[:, idx] + sd
        pred_up = np.expm1(model.predict(X_up.values)).mean()

        # -1 SD
        X_down = X.copy()
        X_down.iloc[:, idx] = X_down.iloc[:, idx] - sd
        pred_down = np.expm1(model.predict(X_down.values)).mean()

        pct_up = 100 * (pred_up - baseline_pred) / baseline_pred
        pct_down = 100 * (pred_down - baseline_pred) / baseline_pred

        deltas_up.append(pct_up)
        deltas_down.append(pct_down)

    # Sort by absolute range
    ranges = [abs(u - d) for u, d in zip(deltas_up, deltas_down)]
    sort_idx = np.argsort(ranges)

    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = range(len(factors))

    for i, si in enumerate(sort_idx):
        color_up = "#E53935" if deltas_up[si] > 0 else "#43A047"
        color_down = "#43A047" if deltas_down[si] < 0 else "#E53935"
        ax.barh(i, deltas_up[si], height=0.4, color=color_up, alpha=0.8)
        ax.barh(i, deltas_down[si], height=0.4, color=color_down, alpha=0.8)

        # Annotate
        if abs(deltas_up[si]) > 1:
            ax.text(deltas_up[si] + (1 if deltas_up[si] > 0 else -1), i,
                    f"{deltas_up[si]:+.0f}%", va="center", fontsize=9)
        if abs(deltas_down[si]) > 1:
            ax.text(deltas_down[si] + (-1 if deltas_down[si] < 0 else 1), i,
                    f"{deltas_down[si]:+.0f}%", va="center", fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels[si] for si in sort_idx], fontsize=10)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Зміна середньої захворюваності (%)")
    ax.set_title("Tornado діаграма: чутливість захворюваності\n"
                 "до зміни кожного фактору на ±1 SD\n"
                 "(червоний = зростання ризику, зелений = зниження)")
    plt.tight_layout()
    plt.savefig(OUT / "tornado_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'tornado_sensitivity.png'}")


# ══════════════════════════════════════════════════════════════
# G. GB vs RIDGE COMPARISON
# ══════════════════════════════════════════════════════════════

def plot_gb_vs_ridge(gb_model, ridge_preds, train_df):
    """Compare GB and Ridge forecasts for baseline scenario."""
    diseases = list(DISEASES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, dk in enumerate(diseases):
        ax = axes[i]
        # Historical
        hist = train_df[train_df["disease"] == dk]
        ax.plot(hist["year"], np.expm1(hist["log_cases"]), "k-o",
                linewidth=1.5, markersize=3, label="SEIR (іст.)" if i == 0 else None)

        # GB forecast (baseline)
        feat_bl = build_scenario_features_pooled(dk, "baseline")
        X_bl = feat_bl[POOLED_FEATURES].values
        gb_preds = np.maximum(np.expm1(gb_model.predict(X_bl)), 0)
        ax.plot(FORECAST_YEARS, gb_preds, color="#1976D2", linewidth=2, linestyle="--",
                label="Gradient Boosting" if i == 0 else None)

        # Ridge forecast (baseline)
        ridge_bl = ridge_preds[(ridge_preds["disease"] == dk) &
                                (ridge_preds["scenario_key"] == "baseline")]
        ax.plot(ridge_bl["year"], ridge_bl["ridge_predicted"],
                color="#FF9800", linewidth=2, linestyle="-.",
                label="Ridge (poly2)" if i == 0 else None)

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    for j in range(len(diseases), len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(),
               loc="lower center", ncol=3, fontsize=10)
    plt.suptitle("Порівняння ML-моделей: Gradient Boosting vs Ridge Regression\n"
                 "(базовий сценарій, 2027–2035)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "gb_vs_ridge_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'gb_vs_ridge_comparison.png'}")


# ══════════════════════════════════════════════════════════════
# H. SUMMARY DASHBOARD
# ══════════════════════════════════════════════════════════════

def plot_summary_dashboard(gb_model, train_df):
    """Single comprehensive figure for the paper."""
    fig = plt.figure(figsize=(20, 16))

    # Layout: 3 rows × 3 cols
    # Row 1: SEIR R_eff timeline | SHAP bar | Tornado
    # Row 2: PDP (4 factors across)
    # Row 3: Forecast comparison (3 scenarios) for key diseases

    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)

    # --- Panel A: Aggregated feature importance (built-in) ---
    ax_a = fig.add_subplot(gs[0, 0:2])
    importances = gb_model.feature_importances_
    labels = [POOLED_FEATURE_LABELS.get(f, f) for f in POOLED_FEATURES]
    idx = np.argsort(importances)
    ax_a.barh(range(len(idx)), importances[idx], color="#1976D2")
    ax_a.set_yticks(range(len(idx)))
    ax_a.set_yticklabels([labels[j] for j in idx], fontsize=9)
    ax_a.set_xlabel("Важливість ознаки", fontsize=9)
    ax_a.set_title("A) Важливість факторів (Gradient Boosting)", fontsize=11)

    # --- Panel B: Tornado ---
    ax_b = fig.add_subplot(gs[0, 2:4])
    X = train_df[POOLED_FEATURES]
    baseline_pred = np.expm1(gb_model.predict(X.values)).mean()
    factors = ["displacement", "wash_deficit", "healthcare_disruption", "vaccination_coverage"]
    t_labels = [POOLED_FEATURE_LABELS[f] for f in factors]
    t_up, t_down = [], []
    for f in factors:
        fi = POOLED_FEATURES.index(f)
        sd = X.iloc[:, fi].std()
        X_u = X.copy(); X_u.iloc[:, fi] += sd
        X_d = X.copy(); X_d.iloc[:, fi] -= sd
        t_up.append(100 * (np.expm1(gb_model.predict(X_u.values)).mean() - baseline_pred) / baseline_pred)
        t_down.append(100 * (np.expm1(gb_model.predict(X_d.values)).mean() - baseline_pred) / baseline_pred)

    ranges = [abs(u - d) for u, d in zip(t_up, t_down)]
    si = np.argsort(ranges)
    for k, s in enumerate(si):
        ax_b.barh(k, t_up[s], height=0.4, color="#E53935" if t_up[s] > 0 else "#43A047", alpha=0.8)
        ax_b.barh(k, t_down[s], height=0.4, color="#43A047" if t_down[s] < 0 else "#E53935", alpha=0.8)
    ax_b.set_yticks(range(len(factors)))
    ax_b.set_yticklabels([t_labels[s] for s in si], fontsize=9)
    ax_b.axvline(x=0, color="black", linewidth=0.5)
    ax_b.set_xlabel("Зміна захворюваності (%)", fontsize=9)
    ax_b.set_title("B) Tornado: чутливість до ±1 SD", fontsize=11)

    # --- Row 2: PDP for 4 factors ---
    for col, f in enumerate(factors):
        ax = fig.add_subplot(gs[1, col])
        fi = POOLED_FEATURES.index(f)
        x_range = np.linspace(X.iloc[:, fi].min(), X.iloc[:, fi].max(), 40)
        pdp_vals = []
        for val in x_range:
            X_c = X.copy(); X_c.iloc[:, fi] = val
            pdp_vals.append(np.expm1(gb_model.predict(X_c.values)).mean())
        ax.plot(x_range, pdp_vals, color="#1976D2", linewidth=2)
        ax.fill_between(x_range, pdp_vals, alpha=0.1, color="#1976D2")
        ax.set_xlabel(POOLED_FEATURE_LABELS[f], fontsize=9)
        if col == 0:
            ax.set_ylabel("Прогноз. захв.", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)
        panel_letter = chr(ord('C') + col)
        ax.set_title(f"{panel_letter}) PDP: {FEATURE_LABELS_UK_SHORT[f]}", fontsize=10)

    # --- Row 3: Forecast for 4 key diseases ---
    key_diseases = ["measles", "pertussis", "diphtheria", "hepatitis_a"]
    for col, dk in enumerate(key_diseases):
        ax = fig.add_subplot(gs[2, col])
        hist = train_df[train_df["disease"] == dk]
        ax.plot(hist["year"], np.expm1(hist["log_cases"]), "k-o",
                linewidth=1.2, markersize=3)

        for sc_key, sc in SCENARIOS.items():
            feat = build_scenario_features_pooled(dk, sc_key)
            preds = np.maximum(np.expm1(gb_model.predict(feat[POOLED_FEATURES].values)), 0)
            ax.plot(FORECAST_YEARS, preds, color=sc["color"], linewidth=1.5, linestyle="--",
                    label=sc["name_uk"] if col == 0 else None)

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{chr(ord('G') + col)}) {DISEASES[dk]['name_uk']}", fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    fig.legend(*fig.axes[-1].get_legend_handles_labels() if any(
        fig.axes[-1].get_legend_handles_labels()[1]) else fig.axes[-4].get_legend_handles_labels(),
               loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("ML-аналіз впливу руйнування інфраструктури на епідемічний ризик в Україні",
                 fontsize=14, y=1.01, fontweight="bold")
    plt.savefig(OUT / "ml_summary_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_summary_dashboard.png'}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Advanced ML Analysis — Ukraine Epidemic Modeling")
    print("=" * 60)

    # 1. Build data
    print("\n[1/7] Building pooled training data...")
    train_df = build_pooled_data()
    train_df.to_csv(DATA / "ml_pooled_training.csv", index=False)
    print(f"  ✓ {len(train_df)} samples (6 diseases × 13 years)")

    # 2. Pooled GB
    print("\n[2/7] Training pooled Gradient Boosting (LOO-CV)...")
    gb_model = train_pooled_model(train_df)

    # 3. SHAP
    print("\n[3/7] SHAP analysis...")
    plot_shap_analysis(gb_model, train_df)

    # 4. PDP
    print("\n[4/7] Partial Dependence Plots...")
    plot_partial_dependence(gb_model, train_df)

    # 5. Linear model
    print("\n[5/7] Ridge regression with interactions...")
    ridge_model, poly, scaler, ridge_preds, ridge_r2 = train_linear_model(train_df)
    plot_gb_vs_ridge(gb_model, ridge_preds, train_df)

    # 6. Tornado
    print("\n[6/7] Tornado sensitivity diagram...")
    plot_tornado(gb_model, train_df)

    # 7. Summary dashboard
    print("\n[7/7] Summary dashboard figure...")
    plot_summary_dashboard(gb_model, train_df)

    print("\n" + "=" * 60)
    print("DONE. Advanced ML outputs:")
    print(f"  SHAP:      {OUT / 'shap_summary.png'}")
    print(f"             {OUT / 'shap_importance_bar.png'}")
    print(f"             {OUT / 'shap_per_disease.png'}")
    print(f"  PDP:       {OUT / 'partial_dependence.png'}")
    print(f"             {OUT / 'partial_dependence_2d.png'}")
    print(f"  Tornado:   {OUT / 'tornado_sensitivity.png'}")
    print(f"  GB vs Ridge: {OUT / 'gb_vs_ridge_comparison.png'}")
    print(f"  Dashboard: {OUT / 'ml_summary_dashboard.png'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
