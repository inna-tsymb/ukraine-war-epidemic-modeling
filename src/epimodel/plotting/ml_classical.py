"""Plotting functions for ml_classical."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from epimodel.ml.features import FEATURE_COLS
from epimodel.params import DISEASES, POP_2024, REPORTING_FRACTION
from epimodel.paths import DATA, OUT
from epimodel.scenarios import SCENARIOS
from epimodel.seir import run_simulation

FEATURE_LABELS_UK = {
    "displacement": "Переміщення населення",
    "wash_deficit": "Дефіцит WASH",
    "healthcare_disruption": "Руйнування охорони здоров'я",
    "vaccination_coverage": "Охоплення вакцинацією",
    "R_eff": "Ефективне R₀",
    "year": "Рік (тренд)",
    "war_period": "Період війни",
}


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
            all_importances.append(
                {
                    "disease": dk,
                    "disease_uk": DISEASES[dk]["name_uk"],
                    "feature": f,
                    "feature_uk": FEATURE_LABELS_UK.get(f, f),
                    "importance": importances[j],
                }
            )

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(
        "Важливість факторів руйнування інфраструктури\n"
        "для прогнозу захворюваності (Gradient Boosting)",
        fontsize=13,
        y=1.02,
    )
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
    ax.set_title(
        "Агреговані фактори ризику: вплив руйнування інфраструктури\n"
        "на захворюваність (Gradient Boosting, 6 хвороб)"
    )
    plt.tight_layout()
    plt.savefig(OUT / "ml_feature_importance_aggregated.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_feature_importance_aggregated.png'}")

    imp_df.to_csv(DATA / "ml_feature_importance.csv", index=False)
    return imp_df


def plot_ml_vs_seir(ml_preds, train_df):
    """Compare ML predictions with SEIR projections."""
    diseases = list(DISEASES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, dk in enumerate(diseases):
        ax = axes[i]

        # Historical (training data)
        hist = train_df[train_df["disease"] == dk]
        ax.plot(
            hist["year"],
            hist["reported_cases"],
            "k-",
            linewidth=1.5,
            label="SEIR (історичні)",
            marker="o",
            markersize=3,
        )

        # ML forecast per scenario
        for sc_key, sc in SCENARIOS.items():
            ml_sc = ml_preds[(ml_preds["disease"] == dk) & (ml_preds["scenario_key"] == sc_key)]
            ax.plot(
                ml_sc["year"],
                ml_sc["ml_predicted_cases"],
                color=sc["color"],
                linewidth=1.5,
                linestyle="--",
                label=sc["name_uk"] if i == 0 else None,
            )

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    for j in range(len(diseases), len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9)
    plt.suptitle("ML-прогноз (Gradient Boosting): захворюваність 2027–2035", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "ml_forecast_all.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_forecast_all.png'}")


def plot_seir_vs_ml_comparison(ml_preds, train_df):
    """Side-by-side SEIR vs ML for baseline scenario — key comparison figure."""
    # Load SEIR forecast data
    seir_summary_path = DATA / "forecast_summary.csv"
    if not seir_summary_path.exists():
        print("  ⚠ forecast_summary.csv not found — run `epimodel forecast` first")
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
        ml_bl = ml_preds[(ml_preds["disease"] == dk) & (ml_preds["scenario_key"] == "baseline")]
        ml_total = ml_bl["ml_predicted_cases"].sum()

        # SEIR baseline (from summary)
        seir_row = seir_summary[
            (seir_summary["Disease"] == disease["name"])
            & (seir_summary["Scenario"] == "Базовий (війна продовжується)")
        ]
        seir_total = seir_row["Total_reported_2027_2035"].values[0] if len(seir_row) > 0 else 0

        # Historical
        hist = train_df[train_df["disease"] == dk]
        ax.plot(
            hist["year"],
            hist["reported_cases"],
            "k-",
            linewidth=1.5,
            label="SEIR (історичні)" if i == 0 else None,
            marker="o",
            markersize=3,
        )

        # ML forecast
        ax.plot(
            ml_bl["year"],
            ml_bl["ml_predicted_cases"],
            color="#1976D2",
            linewidth=2,
            linestyle="--",
            label="ML (Gradient Boosting)" if i == 0 else None,
        )

        # SEIR forecast (re-run baseline)
        rf = REPORTING_FRACTION.get(dk, 0.1)
        seir_df = run_simulation(dk, list(range(2014, 2036)), POP_2024, initial_infected=10)
        seir_yearly = seir_df.groupby("year")["new_infections"].sum() * rf
        fore_years = [y for y in seir_yearly.index if y >= 2027]
        ax.plot(
            fore_years,
            [seir_yearly[y] for y in fore_years],
            color="#E53935",
            linewidth=2,
            linestyle="-.",
            label="SEIR (прогноз)" if i == 0 else None,
        )

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{disease['name_uk']}", fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

        comparison_rows.append(
            {
                "disease": dk,
                "disease_uk": disease["name_uk"],
                "SEIR_total_2027_2035": int(seir_total),
                "ML_total_2027_2035": int(ml_total),
                "ratio_ML_SEIR": round(ml_total / max(seir_total, 1), 2),
            }
        )

    for j in range(len(diseases), len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=10)
    plt.suptitle(
        "Порівняння SEIR vs ML (Gradient Boosting): базовий сценарій 2027–2035", fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig(OUT / "seir_vs_ml_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'seir_vs_ml_comparison.png'}")

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(DATA / "seir_vs_ml_comparison.csv", index=False)
    print(f"  ✓ {DATA / 'seir_vs_ml_comparison.csv'}")
    return comp_df
