#!/usr/bin/env python3
"""
Classical ML Forecasting for War-Related Epidemic Risk in Ukraine

Gradient Boosting model trained on SEIR simulation outputs (2014-2026)
to predict reported disease cases from infrastructure destruction features.

Complements the mechanistic SEIR model with a data-driven approach:
  - Feature importance: quantifies relative impact of each war factor
  - ML vs SEIR comparison: cross-validates both approaches
  - Scenario projections: 2027-2035 under baseline/ceasefire/escalation

Features: displacement, WASH deficit, healthcare disruption,
          vaccination coverage, effective R₀, year trend
Target:   annual reported cases per disease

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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))

# Try importing from seir_model in scripts/ subdir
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
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════
# A. SCENARIO DEFINITIONS (same as ml_forecast.py)
# ══════════════════════════════════════════════════════════════

FORECAST_YEARS = list(range(2027, 2036))
HIST_YEARS = list(range(2014, 2027))

SCENARIOS = {
    "baseline": {
        "name": "Baseline (war continues)",
        "name_uk": "Базовий (війна продовжується)",
        "color": "#E53935",
        "displacement": {y: 0.08 - 0.003 * (y - 2027) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: 0.08 + 0.005 * (y - 2027) for y in FORECAST_YEARS},
        "wash_deficit": {y: 0.06 for y in FORECAST_YEARS},
        "vaccination_modifier": 1.0,
    },
    "ceasefire": {
        "name": "Ceasefire + Recovery",
        "name_uk": "Припинення вогню + відновлення",
        "color": "#43A047",
        "displacement": {y: max(0.02, 0.08 - 0.01 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: max(0.02, 0.08 - 0.008 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: max(0.02, 0.06 - 0.005 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 1.15,
    },
    "escalation": {
        "name": "Escalation",
        "name_uk": "Ескалація",
        "color": "#B71C1C",
        "displacement": {y: min(0.20, 0.10 + 0.012 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: min(0.25, 0.10 + 0.015 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: min(0.30, 0.08 + 0.025 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 0.80,
    },
}


# ══════════════════════════════════════════════════════════════
# B. BUILD TRAINING DATA FROM SEIR SIMULATIONS
# ══════════════════════════════════════════════════════════════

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

            rows.append({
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
            })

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

        rows.append({
            "disease": disease_key,
            "year": y,
            "displacement": disp,
            "wash_deficit": wash,
            "healthcare_disruption": health,
            "vaccination_coverage": vax_cov,
            "R_eff": r_eff_approx,
            "war_period": 3,  # all forecast = war period
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════
# C. TRAIN ML MODELS
# ══════════════════════════════════════════════════════════════

FEATURE_COLS = ["displacement", "wash_deficit", "healthcare_disruption",
                "vaccination_coverage", "R_eff", "year", "war_period"]

FEATURE_LABELS_UK = {
    "displacement": "Переміщення населення",
    "wash_deficit": "Дефіцит WASH",
    "healthcare_disruption": "Руйнування охорони здоров'я",
    "vaccination_coverage": "Охоплення вакцинацією",
    "R_eff": "Ефективне R₀",
    "year": "Рік (тренд)",
    "war_period": "Період війни",
}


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
                n_estimators=100, max_depth=3, learning_rate=0.1,
                min_samples_leaf=2, subsample=0.8, random_state=42,
            )
            m.fit(X[train_idx], y[train_idx])
            cv_preds[test_idx] = m.predict(X[test_idx])

        cv_preds = np.maximum(cv_preds, 0)  # non-negative
        mae = mean_absolute_error(y, cv_preds)
        r2 = r2_score(y, cv_preds)

        models[dk] = model
        metrics.append({
            "disease": dk,
            "disease_uk": DISEASES[dk]["name_uk"],
            "n_samples": len(y),
            "MAE_LOO": round(mae, 1),
            "R2_LOO": round(r2, 3),
            "mean_cases": round(np.mean(y), 1),
            "MAPE_LOO": round(100 * mae / max(np.mean(y), 1), 1),
        })

        print(f"  {DISEASES[dk]['name_uk']:15s}  R²={r2:.3f}  MAE={mae:.0f}  "
              f"MAPE={100*mae/max(np.mean(y),1):.0f}%")

    return models, pd.DataFrame(metrics)


# ══════════════════════════════════════════════════════════════
# D. FEATURE IMPORTANCE ANALYSIS
# ══════════════════════════════════════════════════════════════

def plot_feature_importance(models):
    """Plot feature importance for each disease (what drives incidence?)."""
    diseases = list(DISEASES.keys())
    n = len(diseases)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    all_importances = []

    for i, dk in enumerate(diseases):
        ax = axes[i]
        model = models[dk]
        importances = model.feature_importances_
        labels = [FEATURE_LABELS_UK.get(f, f) for f in FEATURE_COLS]

        # Sort by importance
        idx = np.argsort(importances)
        ax.barh(range(len(idx)), importances[idx], color="#1976D2")
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels([labels[j] for j in idx], fontsize=8)
        ax.set_xlabel("Важливість ознаки", fontsize=8)
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)

        for j, f in enumerate(FEATURE_COLS):
            all_importances.append({
                "disease": dk,
                "disease_uk": DISEASES[dk]["name_uk"],
                "feature": f,
                "feature_uk": FEATURE_LABELS_UK.get(f, f),
                "importance": importances[j],
            })

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Важливість факторів руйнування інфраструктури\n"
                 "для прогнозу захворюваності (Gradient Boosting)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "ml_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_feature_importance.png'}")

    # Aggregated importance across diseases
    imp_df = pd.DataFrame(all_importances)
    fig, ax = plt.subplots(figsize=(10, 5))
    agg = imp_df.groupby("feature_uk")["importance"].mean().sort_values()
    ax.barh(range(len(agg)), agg.values, color="#1976D2")
    ax.set_yticks(range(len(agg)))
    ax.set_yticklabels(agg.index, fontsize=10)
    ax.set_xlabel("Середня важливість ознаки (всі хвороби)")
    ax.set_title("Агреговані фактори ризику: вплив руйнування інфраструктури\n"
                 "на захворюваність (Gradient Boosting, 6 хвороб)")
    plt.tight_layout()
    plt.savefig(OUT / "ml_feature_importance_aggregated.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_feature_importance_aggregated.png'}")

    imp_df.to_csv(DATA / "ml_feature_importance.csv", index=False)
    return imp_df


# ══════════════════════════════════════════════════════════════
# E. SCENARIO FORECASTING WITH ML
# ══════════════════════════════════════════════════════════════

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
                all_predictions.append({
                    "disease": dk,
                    "disease_uk": DISEASES[dk]["name_uk"],
                    "scenario": sc["name_uk"],
                    "scenario_key": sc_key,
                    "year": y,
                    "ml_predicted_cases": preds[j],
                })

    return pd.DataFrame(all_predictions)


def plot_ml_vs_seir(ml_preds, train_df):
    """Compare ML predictions with SEIR projections."""
    diseases = list(DISEASES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, dk in enumerate(diseases):
        ax = axes[i]

        # Historical (training data)
        hist = train_df[train_df["disease"] == dk]
        ax.plot(hist["year"], hist["reported_cases"], "k-", linewidth=1.5,
                label="SEIR (історичні)", marker="o", markersize=3)

        # ML forecast per scenario
        for sc_key, sc in SCENARIOS.items():
            ml_sc = ml_preds[(ml_preds["disease"] == dk) &
                             (ml_preds["scenario_key"] == sc_key)]
            ax.plot(ml_sc["year"], ml_sc["ml_predicted_cases"],
                    color=sc["color"], linewidth=1.5, linestyle="--",
                    label=sc["name_uk"] if i == 0 else None)

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    for j in range(len(diseases), len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(),
               loc="lower center", ncol=4, fontsize=9)
    plt.suptitle("ML-прогноз (Gradient Boosting): захворюваність 2027–2035",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "ml_forecast_all.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_forecast_all.png'}")


def plot_seir_vs_ml_comparison(ml_preds, train_df):
    """Side-by-side SEIR vs ML for baseline scenario — key comparison figure."""
    # Load SEIR forecast data
    seir_summary_path = DATA / "forecast_summary.csv"
    if not seir_summary_path.exists():
        print("  ⚠ forecast_summary.csv not found — run ml_forecast.py first")
        return

    seir_summary = pd.read_csv(seir_summary_path)

    diseases = list(DISEASES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    comparison_rows = []

    for i, dk in enumerate(diseases):
        ax = axes[i]
        disease = DISEASES[dk]

        # ML baseline
        ml_bl = ml_preds[(ml_preds["disease"] == dk) &
                          (ml_preds["scenario_key"] == "baseline")]
        ml_total = ml_bl["ml_predicted_cases"].sum()

        # SEIR baseline (from summary)
        seir_row = seir_summary[(seir_summary["Disease"] == disease["name"]) &
                                 (seir_summary["Scenario"] == "Базовий (війна продовжується)")]
        seir_total = seir_row["Total_reported_2027_2035"].values[0] if len(seir_row) > 0 else 0

        # Historical
        hist = train_df[train_df["disease"] == dk]
        ax.plot(hist["year"], hist["reported_cases"], "k-", linewidth=1.5,
                label="SEIR (історичні)" if i == 0 else None, marker="o", markersize=3)

        # ML forecast
        ax.plot(ml_bl["year"], ml_bl["ml_predicted_cases"],
                color="#1976D2", linewidth=2, linestyle="--",
                label="ML (Gradient Boosting)" if i == 0 else None)

        # SEIR forecast (re-run baseline)
        rf = REPORTING_FRACTION.get(dk, 0.1)
        seir_df = run_simulation(dk, list(range(2014, 2036)), POP_2024, initial_infected=10)
        seir_yearly = seir_df.groupby("year")["new_infections"].sum() * rf
        fore_years = [y for y in seir_yearly.index if y >= 2027]
        ax.plot(fore_years, [seir_yearly[y] for y in fore_years],
                color="#E53935", linewidth=2, linestyle="-.",
                label="SEIR (прогноз)" if i == 0 else None)

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{disease['name_uk']}", fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

        comparison_rows.append({
            "disease": dk,
            "disease_uk": disease["name_uk"],
            "SEIR_total_2027_2035": int(seir_total),
            "ML_total_2027_2035": int(ml_total),
            "ratio_ML_SEIR": round(ml_total / max(seir_total, 1), 2),
        })

    for j in range(len(diseases), len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(),
               loc="lower center", ncol=3, fontsize=10)
    plt.suptitle("Порівняння SEIR vs ML (Gradient Boosting): базовий сценарій 2027–2035",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "seir_vs_ml_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'seir_vs_ml_comparison.png'}")

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(DATA / "seir_vs_ml_comparison.csv", index=False)
    print(f"  ✓ {DATA / 'seir_vs_ml_comparison.csv'}")
    return comp_df


# ══════════════════════════════════════════════════════════════
# F. ML SUMMARY TABLE
# ══════════════════════════════════════════════════════════════

def generate_ml_summary(ml_preds):
    """Summary table of ML forecasts by disease and scenario."""
    rows = []
    for dk in DISEASES:
        d = DISEASES[dk]
        for sc_key, sc in SCENARIOS.items():
            sc_data = ml_preds[(ml_preds["disease"] == dk) &
                                (ml_preds["scenario_key"] == sc_key)]
            total = sc_data["ml_predicted_cases"].sum()
            peak_year = sc_data.loc[sc_data["ml_predicted_cases"].idxmax(), "year"]
            peak_cases = sc_data["ml_predicted_cases"].max()

            rows.append({
                "Disease_uk": d["name_uk"],
                "Scenario": sc["name_uk"],
                "ML_total_2027_2035": int(total),
                "ML_peak_year": int(peak_year),
                "ML_peak_cases": int(peak_cases),
                "Est_deaths_disrupted": int(total * d["cfr_disrupted"]),
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "ml_forecast_summary.csv", index=False)
    return summary


# ══════════════════════════════════════════════════════════════
# G. MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Classical ML Epidemic Forecasting — Ukraine 2027–2035")
    print("Gradient Boosting + Infrastructure Destruction Features")
    print("=" * 60)

    # --- 1. Build training data ---
    print("\n[1/6] Building training data from SEIR simulations...")
    train_df = build_training_data()
    train_df.to_csv(DATA / "ml_training_data.csv", index=False)
    print(f"  ✓ {len(train_df)} samples ({len(DISEASES)} diseases × {len(HIST_YEARS)} years)")

    # --- 2. Train models ---
    print("\n[2/6] Training Gradient Boosting models (LOO-CV)...")
    models, metrics_df = train_per_disease_models(train_df)
    metrics_df.to_csv(DATA / "ml_model_metrics.csv", index=False)
    print(f"  ✓ {DATA / 'ml_model_metrics.csv'}")

    # --- 3. Feature importance ---
    print("\n[3/6] Feature importance analysis...")
    imp_df = plot_feature_importance(models)

    # --- 4. Scenario forecasts ---
    print("\n[4/6] ML scenario forecasts 2027-2035...")
    ml_preds = ml_forecast_scenarios(models, train_df)
    ml_preds.to_csv(DATA / "ml_predictions.csv", index=False)
    plot_ml_vs_seir(ml_preds, train_df)

    # --- 5. SEIR vs ML comparison ---
    print("\n[5/6] SEIR vs ML comparison...")
    comp_df = plot_seir_vs_ml_comparison(ml_preds, train_df)
    if comp_df is not None:
        print(comp_df.to_string(index=False))

    # --- 6. Summary ---
    print("\n[6/6] ML forecast summary...")
    summary = generate_ml_summary(ml_preds)
    print(summary[["Disease_uk", "Scenario", "ML_total_2027_2035",
                    "ML_peak_year", "Est_deaths_disrupted"]].to_string(index=False))

    print("\n" + "=" * 60)
    print("DONE. ML analysis outputs:")
    print(f"  - Feature importance: {OUT / 'ml_feature_importance.png'}")
    print(f"  - Aggregated factors: {OUT / 'ml_feature_importance_aggregated.png'}")
    print(f"  - ML forecasts:      {OUT / 'ml_forecast_all.png'}")
    print(f"  - SEIR vs ML:        {OUT / 'seir_vs_ml_comparison.png'}")
    print(f"  - Training data:     {DATA / 'ml_training_data.csv'}")
    print(f"  - Model metrics:     {DATA / 'ml_model_metrics.csv'}")
    print(f"  - Predictions:       {DATA / 'ml_predictions.csv'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
