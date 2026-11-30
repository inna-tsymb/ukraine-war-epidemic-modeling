#!/usr/bin/env python3
"""
Scenario-Based Epidemic Forecasting for Ukraine (2027-2035)

Extends SEIR model with scenario projections + Monte Carlo ensemble
to project outbreak risks under different war scenarios.

Diseases: measles, hepatitis A, pertussis, diphtheria, cholera, polio
Scenarios:
  - Baseline (war continues at current intensity)
  - Ceasefire (gradual infrastructure recovery)
  - Escalation (worsening displacement + WASH)
  - Combined epidemics (co-circulation risk)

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
from itertools import combinations

# Add parent for SEIR model imports
sys.path.insert(0, str(Path(__file__).parent))
from seir_model import (
    DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
    WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
    run_simulation, compute_effective_params
)

# Must match INITIAL_IMMUNITY in seir_model.py
INITIAL_IMMUNITY = {
    "measles": 0.945,
    "hepatitis_a": 0.50,
    "pertussis": 0.90,
    "diphtheria": 0.95,
    "cholera": 0.05,
    "polio": 0.95,
}

OUT = Path(__file__).parent.parent / "outputs"
DATA = Path(__file__).parent.parent / "data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════
# A. FUTURE SCENARIO DEFINITIONS (2027-2035)
# ══════════════════════════════════════════════════════════════

FORECAST_YEARS = list(range(2027, 2036))

SCENARIOS = {
    "baseline": {
        "name": "Baseline (war continues)",
        "name_uk": "Базовий (війна продовжується)",
        "color": "#E53935",
        "displacement": {y: 0.08 - 0.003 * (y - 2027) for y in FORECAST_YEARS},  # slow decline
        "healthcare_disruption": {y: 0.08 + 0.005 * (y - 2027) for y in FORECAST_YEARS},
        "wash_deficit": {y: 0.06 for y in FORECAST_YEARS},
        "vaccination_modifier": 1.0,  # current trajectory
    },
    "ceasefire": {
        "name": "Ceasefire + Recovery",
        "name_uk": "Припинення вогню + відновлення",
        "color": "#43A047",
        "displacement": {y: max(0.02, 0.08 - 0.01 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: max(0.02, 0.08 - 0.008 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: max(0.02, 0.06 - 0.005 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 1.15,  # improved coverage
    },
    "escalation": {
        "name": "Escalation",
        "name_uk": "Ескалація",
        "color": "#B71C1C",
        "displacement": {y: min(0.20, 0.10 + 0.012 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: min(0.25, 0.10 + 0.015 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: min(0.30, 0.08 + 0.025 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 0.80,  # declining coverage
    },
}


def extend_time_series(base_dict, scenario_dict, forecast_years):
    """Merge historical data with scenario projections."""
    merged = dict(base_dict)
    merged.update(scenario_dict)
    return merged


# ══════════════════════════════════════════════════════════════
# B. SEIR-BASED FORECASTING ENGINE
# ══════════════════════════════════════════════════════════════

def forecast_disease(disease_key, scenario_key="baseline"):
    """
    Run SEIR forecast for 2014-2035 under a given scenario.
    Historical period (2014-2026) uses actual data.
    Forecast period (2027-2035) uses scenario projections.
    """
    scenario = SCENARIOS[scenario_key]

    # Temporarily patch global dicts for forecast years
    orig_displ = dict(DISPLACEMENT)
    orig_health = dict(HEALTHCARE_DISRUPTION)
    orig_wash = dict(WASH_DEFICIT)

    # Extend with scenario values
    DISPLACEMENT.update(scenario["displacement"])
    HEALTHCARE_DISRUPTION.update(scenario["healthcare_disruption"])
    WASH_DEFICIT.update(scenario["wash_deficit"])

    # Adjust vaccination if modifier != 1.0
    orig_vax = {}
    vax_key = DISEASES[disease_key]["vaccine_key"]
    if vax_key and vax_key in VACCINATION:
        orig_vax = dict(VACCINATION[vax_key])
        mod = scenario["vaccination_modifier"]
        for y in FORECAST_YEARS:
            base_cov = VACCINATION[vax_key].get(2026, VACCINATION[vax_key].get(2025, 85))
            VACCINATION[vax_key][y] = min(99, int(base_cov * mod))

    # Run full simulation
    all_years = list(range(2014, 2036))
    df = run_simulation(disease_key, all_years, POP_2024, initial_infected=10)

    # Restore globals
    DISPLACEMENT.clear(); DISPLACEMENT.update(orig_displ)
    HEALTHCARE_DISRUPTION.clear(); HEALTHCARE_DISRUPTION.update(orig_health)
    WASH_DEFICIT.clear(); WASH_DEFICIT.update(orig_wash)
    if vax_key and vax_key in VACCINATION and orig_vax:
        VACCINATION[vax_key].clear(); VACCINATION[vax_key].update(orig_vax)

    # Add reporting-adjusted cases
    rf = REPORTING_FRACTION.get(disease_key, 0.1)
    df["reported_cases"] = df["new_infections"] * rf

    return df


# ══════════════════════════════════════════════════════════════
# C. ENSEMBLE FORECAST WITH UNCERTAINTY
# ══════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════
# D. PLOTTING FUNCTIONS
# ══════════════════════════════════════════════════════════════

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
            ax.plot(hist_years, [yearly[y] for y in hist_years],
                    "k-", linewidth=2, label="Historical (modeled)")

        ax.plot(fore_years, [yearly[y] for y in fore_years],
                color=sc["color"], linewidth=2, linestyle="--",
                label=f"Forecast: {sc['name_uk']}")

    # Vertical line at forecast boundary
    ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.7)
    ax.text(2026.6, ax.get_ylim()[1] * 0.95, "← Історичні | Прогноз →",
            fontsize=8, color="gray")

    ax.set_xlabel("Рік")
    ax.set_ylabel("Зареєстровані випадки (модельовані)")
    ax.set_title(f"{disease['name_uk']} ({disease['name']}): "
                 f"Прогноз 2027–2035 за сценаріями")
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
            ax.plot(fore_years, [yearly[y] for y in fore_years],
                    color=sc["color"], linewidth=1.5,
                    label=sc["name_uk"] if i == 0 else None)

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{disease['name_uk']}", fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    # Hide extra subplot if odd number
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(),
               loc="lower center", ncol=3, fontsize=9)
    plt.suptitle("Прогноз епідемій в Україні 2027–2035: три сценарії",
                 fontsize=13, y=1.01)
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
        ax.plot(years, medians, color=sc["color"], linewidth=2,
                label=f"{sc['name_uk']} (median ± 80% CI)")

    ax.set_xlabel("Рік")
    ax.set_ylabel("Зареєстровані випадки")
    ax.set_title(f"{disease['name_uk']}: Ансамблевий прогноз з інтервалами невизначеності (R₀ ±20%)")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(mticker.EngFormatter())
    plt.tight_layout()
    plt.savefig(OUT / f"ensemble_{disease_key}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / f'ensemble_{disease_key}.png'}")


# ══════════════════════════════════════════════════════════════
# E. CO-CIRCULATION / COMBINED EPIDEMIC RISK
# ══════════════════════════════════════════════════════════════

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

            results.append({
                "scenario": sc["name"],
                "year": y,
                "n_above_threshold": len(above_threshold),
                "diseases_above": ", ".join(above_threshold) if above_threshold else "none",
                **{f"R_eff_{dk}": r_effs[dk] for dk in diseases},
            })

        # Restore
        DISPLACEMENT.clear(); DISPLACEMENT.update(orig_displ)
        HEALTHCARE_DISRUPTION.clear(); HEALTHCARE_DISRUPTION.update(orig_health)
        WASH_DEFICIT.clear(); WASH_DEFICIT.update(orig_wash)

    return pd.DataFrame(results)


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

        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn_r",
                       vmin=0, vmax=3)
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
                ax.text(j, k, f"{val:.1f}", ha="center", va="center",
                        fontsize=7, color=color)

    plt.colorbar(im, ax=axes, label="True R_eff", shrink=0.8)
    plt.suptitle("Ризик епідемій: True R_eff за хворобою, сценарієм та роком\n"
                 "(червоний = R_eff > 1 = епідемічний потенціал)",
                 fontsize=12, y=1.05)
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

        ax.plot(sc_data["year"], sc_data["n_above_threshold"],
                color=sc["color"], linewidth=2, marker="o",
                label=sc["name_uk"])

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


# ══════════════════════════════════════════════════════════════
# F. PAIRWISE CO-CIRCULATION ANALYSIS
# ══════════════════════════════════════════════════════════════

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

    DISPLACEMENT.clear(); DISPLACEMENT.update(orig_displ)
    HEALTHCARE_DISRUPTION.clear(); HEALTHCARE_DISRUPTION.update(orig_health)
    WASH_DEFICIT.clear(); WASH_DEFICIT.update(orig_wash)

    # Build pair overlap matrix
    n_pairs = len(pairs)
    fig, ax = plt.subplots(figsize=(12, 6))

    pair_labels = []
    overlap_counts = []

    for d1, d2 in pairs:
        label = f"{DISEASES[d1]['name_uk']}\n+ {DISEASES[d2]['name_uk']}"
        pair_labels.append(label)
        count = sum(1 for y in FORECAST_YEARS
                    if reff_data[d1][y] > 1 and reff_data[d2][y] > 1)
        overlap_counts.append(count)

    colors = ["#43A047" if c == 0 else "#FFA726" if c <= 3
              else "#E53935" for c in overlap_counts]

    bars = ax.barh(range(n_pairs), overlap_counts, color=colors)
    ax.set_yticks(range(n_pairs))
    ax.set_yticklabels(pair_labels, fontsize=8)
    ax.set_xlabel("Роки одночасного R_eff > 1 (з 9)")
    ax.set_title("Ризик одночасних спалахів пар хвороб (сценарій ескалації, 2027–2035)")

    for bar, count in zip(bars, overlap_counts):
        if count > 0:
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                    str(count), va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT / "pairwise_risk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'pairwise_risk.png'}")


# ══════════════════════════════════════════════════════════════
# G. SCENARIO SUMMARY TABLE
# ══════════════════════════════════════════════════════════════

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

            rows.append({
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
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "forecast_summary.csv", index=False)
    print(f"  ✓ {DATA / 'forecast_summary.csv'}")
    return summary


# ══════════════════════════════════════════════════════════════
# H. MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Scenario-Based Epidemic Forecasting — Ukraine 2027–2035")
    print("=" * 60)

    # --- 1. Individual disease forecasts (3 scenarios each) ---
    print("\n[1/6] Individual disease forecasts...")
    for dk in DISEASES:
        print(f"  {DISEASES[dk]['name_uk']}...")
        plot_forecast_single(dk)

    # --- 2. All diseases comparison ---
    print("\n[2/6] All-disease multi-panel forecast...")
    plot_forecast_all_diseases()

    # --- 3. Ensemble with uncertainty ---
    print("\n[3/6] Ensemble forecasts with prediction intervals...")
    for dk in DISEASES:
        print(f"  {DISEASES[dk]['name_uk']}...")
        plot_ensemble_uncertainty(dk)

    # --- 4. Combined epidemic risk ---
    print("\n[4/6] Combined epidemic risk analysis...")
    risk_df = compute_combined_risk()
    risk_df.to_csv(DATA / "combined_risk.csv", index=False)
    plot_combined_risk(risk_df)

    # --- 5. Concurrent + pairwise risk ---
    print("\n[5/6] Concurrent and pairwise epidemic risk...")
    plot_concurrent_epidemics()
    plot_pairwise_risk()

    # --- 6. Summary table ---
    print("\n[6/6] Forecast summary table...")
    summary = generate_forecast_summary()
    print(summary[["Disease_uk", "Scenario", "Total_reported_2027_2035",
                    "Peak_year", "Est_deaths_disrupted"]].to_string(index=False))

    print("\n" + "=" * 60)
    print(f"DONE. {len(list(OUT.glob('forecast_*.png')))} forecast plots saved")
    print(f"      {len(list(OUT.glob('ensemble_*.png')))} ensemble plots saved")
    print(f"      + combined risk heatmap + pairwise risk")
    print("=" * 60)


if __name__ == "__main__":
    main()
