#!/usr/bin/env python3
"""
Patch v9: Fix ml_forecast.py
1. Replace hardcoded immunity with import from INITIAL_IMMUNITY
2. Fix ensemble_forecast to compute uncertainty PER scenario
3. Rename script references from "ML" to "Scenario Projection"
"""
from pathlib import Path

target = Path(__file__).parent
ml_file = None
for p in [target / "scripts" / "ml_forecast.py",
          Path.home() / "projects" / "projects" / "ukraine-war-epidemic-modeling" / "scripts" / "ml_forecast.py"]:
    if p.exists():
        ml_file = p
        break

if ml_file is None:
    print("ERROR: ml_forecast.py not found")
    exit(1)

code = ml_file.read_text()

# ══════════════════════════════════════════════════════════════
# FIX 1: Import INITIAL_IMMUNITY from seir_model
# ══════════════════════════════════════════════════════════════
old_import = """from seir_model import (
    DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
    WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
    run_simulation, compute_effective_params
)"""

new_import = """from seir_model import (
    DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
    WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
    INITIAL_IMMUNITY,
    run_simulation, compute_effective_params
)"""

if old_import in code:
    code = code.replace(old_import, new_import)
    print("  ✓ Added INITIAL_IMMUNITY to imports")
else:
    print("  ⚠ Import block not found — check manually")

# ══════════════════════════════════════════════════════════════
# FIX 2: Replace hardcoded immunity dicts with INITIAL_IMMUNITY
# ══════════════════════════════════════════════════════════════

# In compute_combined_risk()
old_imm_1 = """                imm = {"measles": 0.93, "hepatitis_a": 0.50, "pertussis": 0.75,
                       "diphtheria": 0.80, "cholera": 0.05, "polio": 0.70}
                true_reff = params["R_eff"] * (1 - imm[dk])"""

new_imm_1 = """                imm = INITIAL_IMMUNITY[dk]
                true_reff = params["R_eff"] * (1 - imm)"""

if old_imm_1 in code:
    code = code.replace(old_imm_1, new_imm_1)
    print("  ✓ Fixed hardcoded immunity in compute_combined_risk()")
else:
    print("  ⚠ Hardcoded immunity block 1 not found — check manually")

# In plot_pairwise_risk()
old_imm_2 = """    imm = {"measles": 0.93, "hepatitis_a": 0.50, "pertussis": 0.75,
           "diphtheria": 0.80, "cholera": 0.05, "polio": 0.70}

    reff_data = {}
    for dk in diseases:
        reff_data[dk] = {}
        for y in FORECAST_YEARS:
            params = compute_effective_params(dk, y)
            reff_data[dk][y] = params["R_eff"] * (1 - imm[dk])"""

new_imm_2 = """    reff_data = {}
    for dk in diseases:
        reff_data[dk] = {}
        imm = INITIAL_IMMUNITY[dk]
        for y in FORECAST_YEARS:
            params = compute_effective_params(dk, y)
            reff_data[dk][y] = params["R_eff"] * (1 - imm)"""

if old_imm_2 in code:
    code = code.replace(old_imm_2, new_imm_2)
    print("  ✓ Fixed hardcoded immunity in plot_pairwise_risk()")
else:
    print("  ⚠ Hardcoded immunity block 2 not found — check manually")

# ══════════════════════════════════════════════════════════════
# FIX 3: Fix ensemble_forecast to work PER SCENARIO
# ══════════════════════════════════════════════════════════════

old_ensemble = '''def ensemble_forecast(disease_key, n_samples=50):
    """
    Monte Carlo ensemble: perturb R₀, initial immunity, and
    war modifiers to generate prediction intervals.
    """
    disease = DISEASES[disease_key]
    base_R0 = disease["R0"]
    rng = np.random.default_rng(42)

    yearly_cases = {y: [] for y in FORECAST_YEARS}

    for _ in range(n_samples):
        # Perturb parameters ±20%
        disease["R0"] = base_R0 * rng.uniform(0.8, 1.2)

        for sc_key in SCENARIOS:
            df = forecast_disease(disease_key, sc_key)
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
    return stats'''

new_ensemble = '''def ensemble_forecast(disease_key, scenario_key="baseline", n_samples=50):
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
    return stats'''

if old_ensemble in code:
    code = code.replace(old_ensemble, new_ensemble)
    print("  ✓ Fixed ensemble_forecast: now per-scenario")
else:
    print("  ⚠ ensemble_forecast block not found — check manually")

# ══════════════════════════════════════════════════════════════
# FIX 4: Update plot_ensemble_uncertainty to show all 3 scenarios
# ══════════════════════════════════════════════════════════════

old_plot_ensemble = '''def plot_ensemble_uncertainty(disease_key):
    """Plot ensemble forecast with prediction intervals."""
    fig, ax = plt.subplots(figsize=(10, 5))
    disease = DISEASES[disease_key]

    stats = ensemble_forecast(disease_key, n_samples=50)
    years = sorted(stats.keys())
    medians = [stats[y]["median"] for y in years]
    p10 = [stats[y]["p10"] for y in years]
    p25 = [stats[y]["p25"] for y in years]
    p75 = [stats[y]["p75"] for y in years]
    p90 = [stats[y]["p90"] for y in years]

    ax.fill_between(years, p10, p90, alpha=0.15, color="#E53935",
                    label="80% prediction interval")
    ax.fill_between(years, p25, p75, alpha=0.3, color="#E53935",
                    label="50% prediction interval")
    ax.plot(years, medians, "r-", linewidth=2, label="Median forecast")

    ax.set_xlabel("Рік")
    ax.set_ylabel("Зареєстровані випадки")
    ax.set_title(f"{disease['name_uk']}: Ансамблевий прогноз з інтервалами невизначеності")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.EngFormatter())
    plt.tight_layout()
    plt.savefig(OUT / f"ensemble_{disease_key}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / f'ensemble_{disease_key}.png'}")'''

new_plot_ensemble = '''def plot_ensemble_uncertainty(disease_key):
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
    print(f"  ✓ {OUT / f'ensemble_{disease_key}.png'}")'''

if old_plot_ensemble in code:
    code = code.replace(old_plot_ensemble, new_plot_ensemble)
    print("  ✓ Fixed plot_ensemble_uncertainty: shows all 3 scenarios")
else:
    print("  ⚠ plot_ensemble_uncertainty block not found — check manually")

# ══════════════════════════════════════════════════════════════
# FIX 5: Update title from "ML" to accurate description
# ══════════════════════════════════════════════════════════════

code = code.replace(
    'ML-Based Epidemic Forecasting for Ukraine (2027-2035)',
    'Scenario-Based Epidemic Forecasting for Ukraine (2027-2035)'
)
code = code.replace(
    "Uses SEIR simulation outputs as features + Prophet/ensemble methods",
    "Extends SEIR model with scenario projections + Monte Carlo ensemble"
)
code = code.replace(
    '"ML / Ensemble Epidemic Forecasting — Ukraine 2027–2035"',
    '"Scenario-Based Epidemic Forecasting — Ukraine 2027–2035"'
)
print("  ✓ Updated title/docstring from 'ML' to 'Scenario-Based'")

# ══════════════════════════════════════════════════════════════
# FIX 6: Run ensemble for ALL diseases, not just 3
# ══════════════════════════════════════════════════════════════

old_ensemble_main = '''    for dk in ["measles", "cholera", "diphtheria"]:'''
new_ensemble_main = '''    for dk in DISEASES:'''

if old_ensemble_main in code:
    code = code.replace(old_ensemble_main, new_ensemble_main)
    print("  ✓ Ensemble now runs for ALL 6 diseases")

# Save
ml_file.write_text(code)
print(f"\n✓ Patched: {ml_file}")
print("\nRun:  python scripts/ml_forecast.py")
