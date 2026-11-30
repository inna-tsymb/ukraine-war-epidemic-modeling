"""Plotting functions for forecast."""

from itertools import combinations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from epimodel.ml.forecast import compute_combined_risk, ensemble_forecast, forecast_disease
from epimodel.params import (
    DISEASES,
    DISPLACEMENT,
    HEALTHCARE_DISRUPTION,
    INITIAL_IMMUNITY,
    WASH_DEFICIT,
)
from epimodel.paths import OUT
from epimodel.scenarios import FORECAST_YEARS, SCENARIOS
from epimodel.seir import compute_effective_params


def plot_forecast_single(disease_key):
    """Plot 3-scenario forecast for one disease."""
    fig, ax = plt.subplots(figsize=(12, 5))
    disease = DISEASES[disease_key]

    for sc_key, sc in SCENARIOS.items():
        df = forecast_disease(disease_key, sc_key)

        # Aggregate yearly
        yearly = df.groupby("year")["reported_cases"].sum()

        # Historical vs forecast
        hist_years = [y for y in yearly.index if y <= 2026]
        fore_years = [y for y in yearly.index if y >= 2026]  # overlap at 2026

        if sc_key == "baseline":
            ax.plot(
                hist_years,
                [yearly[y] for y in hist_years],
                "k-",
                linewidth=2,
                label="Historical (modeled)",
            )

        ax.plot(
            fore_years,
            [yearly[y] for y in fore_years],
            color=sc["color"],
            linewidth=2,
            linestyle="--",
            label=f"Forecast: {sc['name_uk']}",
        )

    # Vertical line at forecast boundary
    ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.7)
    ax.text(2026.6, ax.get_ylim()[1] * 0.95, "← Історичні | Прогноз →", fontsize=8, color="gray")

    ax.set_xlabel("Рік")
    ax.set_ylabel("Зареєстровані випадки (модельовані)")
    ax.set_title(f"{disease['name_uk']} ({disease['name']}): Прогноз 2027–2035 за сценаріями")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.EngFormatter())
    plt.tight_layout()
    plt.savefig(OUT / f"forecast_{disease_key}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / f'forecast_{disease_key}.png'}")


def plot_forecast_all_diseases():
    """Multi-panel forecast: all diseases, baseline scenario."""
    diseases = list(DISEASES.keys())
    n = len(diseases)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, dk in enumerate(diseases):
        ax = axes[i]
        disease = DISEASES[dk]

        for sc_key, sc in SCENARIOS.items():
            df = forecast_disease(dk, sc_key)
            yearly = df.groupby("year")["reported_cases"].sum()

            fore_years = [y for y in yearly.index if y >= 2026]
            ax.plot(
                fore_years,
                [yearly[y] for y in fore_years],
                color=sc["color"],
                linewidth=1.5,
                label=sc["name_uk"] if i == 0 else None,
            )

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{disease['name_uk']}", fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    # Hide extra subplot if odd number
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
    plt.suptitle("Прогноз епідемій в Україні 2027–2035: три сценарії", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "forecast_all_diseases.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'forecast_all_diseases.png'}")


def plot_ensemble_uncertainty(disease_key):
    """Plot ensemble forecast with prediction intervals for each scenario."""
    fig, ax = plt.subplots(figsize=(12, 6))
    disease = DISEASES[disease_key]

    for sc_key, sc in SCENARIOS.items():
        stats = ensemble_forecast(disease_key, scenario_key=sc_key, n_samples=50)
        years = sorted(stats.keys())
        medians = [stats[y]["median"] for y in years]
        p10 = [stats[y]["p10"] for y in years]
        p90 = [stats[y]["p90"] for y in years]

        ax.fill_between(years, p10, p90, alpha=0.12, color=sc["color"])
        ax.plot(
            years,
            medians,
            color=sc["color"],
            linewidth=2,
            label=f"{sc['name_uk']} (median ± 80% CI)",
        )

    ax.set_xlabel("Рік")
    ax.set_ylabel("Зареєстровані випадки")
    ax.set_title(
        f"{disease['name_uk']}: Ансамблевий прогноз з інтервалами невизначеності (R₀ ±20%)"
    )
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.EngFormatter())
    plt.tight_layout()
    plt.savefig(OUT / f"ensemble_{disease_key}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / f'ensemble_{disease_key}.png'}")


def plot_combined_risk(risk_df):
    """Heatmap of co-circulation risk by scenario and year."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    diseases = list(DISEASES.keys())
    disease_labels = [DISEASES[dk]["name_uk"] for dk in diseases]

    for i, (sc_key, sc) in enumerate(SCENARIOS.items()):
        ax = axes[i]
        sc_data = risk_df[risk_df["scenario"] == sc["name"]]

        # Build heatmap matrix: diseases × years
        matrix = np.zeros((len(diseases), len(FORECAST_YEARS)))
        for j, y in enumerate(FORECAST_YEARS):
            row = sc_data[sc_data["year"] == y]
            if len(row) > 0:
                for k, dk in enumerate(diseases):
                    matrix[k, j] = row[f"R_eff_{dk}"].values[0]

        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=3)
        ax.set_xticks(range(len(FORECAST_YEARS)))
        ax.set_xticklabels(FORECAST_YEARS, rotation=45, fontsize=8)
        ax.set_yticks(range(len(diseases)))
        ax.set_yticklabels(disease_labels, fontsize=9)
        ax.set_title(sc["name_uk"], fontsize=10)

        # Annotate values
        for k in range(len(diseases)):
            for j in range(len(FORECAST_YEARS)):
                val = matrix[k, j]
                color = "white" if val > 2 else "black"
                ax.text(j, k, f"{val:.1f}", ha="center", va="center", fontsize=7, color=color)

    plt.colorbar(im, ax=axes, label="True R_eff", shrink=0.8)
    plt.suptitle(
        "Ризик епідемій: True R_eff за хворобою, сценарієм та роком\n"
        "(червоний = R_eff > 1 = епідемічний потенціал)",
        fontsize=12,
        y=1.05,
    )
    plt.tight_layout()
    plt.savefig(OUT / "combined_risk_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'combined_risk_heatmap.png'}")


def plot_concurrent_epidemics():
    """Plot number of diseases above epidemic threshold over time."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for sc_key, sc in SCENARIOS.items():
        risk_df = compute_combined_risk()
        sc_data = risk_df[risk_df["scenario"] == sc["name"]]

        ax.plot(
            sc_data["year"],
            sc_data["n_above_threshold"],
            color=sc["color"],
            linewidth=2,
            marker="o",
            label=sc["name_uk"],
        )

    ax.set_xlabel("Рік")
    ax.set_ylabel("Кількість хвороб з R_eff > 1")
    ax.set_title("Ризик одночасних епідемій: кількість хвороб з епідемічним потенціалом")
    ax.legend()
    ax.set_yticks(range(0, len(DISEASES) + 1))
    ax.axhline(y=3, color="orange", linestyle="--", alpha=0.5, label="")
    ax.text(2035.2, 3, "Критичний\nпоріг", fontsize=8, color="orange", va="center")
    plt.tight_layout()
    plt.savefig(OUT / "concurrent_epidemic_risk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'concurrent_epidemic_risk.png'}")


def plot_pairwise_risk():
    """
    For each pair of diseases, show years where BOTH have R_eff > 1
    under escalation scenario (worst case).
    """
    diseases = list(DISEASES.keys())
    pairs = list(combinations(diseases, 2))

    # Compute R_eff for escalation
    sc = SCENARIOS["escalation"]
    orig_displ = dict(DISPLACEMENT)
    orig_health = dict(HEALTHCARE_DISRUPTION)
    orig_wash = dict(WASH_DEFICIT)
    DISPLACEMENT.update(sc["displacement"])
    HEALTHCARE_DISRUPTION.update(sc["healthcare_disruption"])
    WASH_DEFICIT.update(sc["wash_deficit"])

    reff_data = {}
    for dk in diseases:
        reff_data[dk] = {}
        imm = INITIAL_IMMUNITY[dk]
        for y in FORECAST_YEARS:
            params = compute_effective_params(dk, y)
            reff_data[dk][y] = params["R_eff"] * (1 - imm)

    DISPLACEMENT.clear()
    DISPLACEMENT.update(orig_displ)
    HEALTHCARE_DISRUPTION.clear()
    HEALTHCARE_DISRUPTION.update(orig_health)
    WASH_DEFICIT.clear()
    WASH_DEFICIT.update(orig_wash)

    # Build pair overlap matrix
    n_pairs = len(pairs)
    fig, ax = plt.subplots(figsize=(12, 6))

    pair_labels = []
    overlap_counts = []

    for d1, d2 in pairs:
        label = f"{DISEASES[d1]['name_uk']}\n+ {DISEASES[d2]['name_uk']}"
        pair_labels.append(label)
        count = sum(1 for y in FORECAST_YEARS if reff_data[d1][y] > 1 and reff_data[d2][y] > 1)
        overlap_counts.append(count)

    colors = ["#43A047" if c == 0 else "#FFA726" if c <= 3 else "#E53935" for c in overlap_counts]

    bars = ax.barh(range(n_pairs), overlap_counts, color=colors)
    ax.set_yticks(range(n_pairs))
    ax.set_yticklabels(pair_labels, fontsize=8)
    ax.set_xlabel("Роки одночасного R_eff > 1 (з 9)")
    ax.set_title("Ризик одночасних спалахів пар хвороб (сценарій ескалації, 2027–2035)")

    for bar, count in zip(bars, overlap_counts):
        if count > 0:
            ax.text(
                bar.get_width() + 0.1,
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(OUT / "pairwise_risk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'pairwise_risk.png'}")
