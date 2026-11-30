#!/usr/bin/env python3
"""
Patch script for seir_model.py — fixes 5 issues:
1. Birth double-counting (ODE + yearly loop both add births)
2. Missing annual importation mechanism
3. Cholera R₀ too high for modern water infrastructure
4. Diphtheria initial immunity too low
5. Measles needs year-specific importation for 2017-2019 calibration

Run: python patch_seir.py
Then: python scripts/seir_model.py
"""
import re

FILE = "scripts/seir_model.py"

with open(FILE, "r") as f:
    code = f.read()

# ═══════════════════════════════════════════════════════════
# FIX 1: Cholera R₀ — 2.5 → 1.5
# Rationale: Ukraine has modern water treatment infrastructure.
# Cholera was essentially absent pre-war. Effective R₀ reflects
# baseline sanitation. War-driven WASH deficit amplifies via β_eff.
# ═══════════════════════════════════════════════════════════
code = code.replace(
    '"R0": 2.5,            # Mukandavire et al. 2011; range 1.5-4.0',
    '"R0": 1.5,            # Effective R₀ for population with baseline water treatment (Mukandavire 2011: 1.5-4.0)'
)

# ═══════════════════════════════════════════════════════════
# FIX 2: Replace run_simulation birth/vax/import logic
# ═══════════════════════════════════════════════════════════

# Fix initial immunity values and add importation dict
old_immunity = '''    # --- Realistic initial immunity based on historical vaccination ---
    INITIAL_IMMUNITY = {
        "measles": 0.93,       # high historical MCV coverage pre-2014
        "hepatitis_a": 0.50,   # natural immunity only, no routine vaccination
        "pertussis": 0.75,     # moderate DTP coverage, waning immunity
        "diphtheria": 0.80,    # higher than pertussis: toxoid immunity more durable
        "cholera": 0.05,       # minimal natural immunity; no prior vaccination
        "polio": 0.70,         # moderate from historical OPV campaigns, but waning
    }
    base_immunity = INITIAL_IMMUNITY[disease_key]

    I0 = initial_infected
    E0 = I0 * 2'''

new_immunity = '''    # --- Realistic initial immunity based on historical vaccination ---
    INITIAL_IMMUNITY = {
        "measles": 0.93,       # Soviet-era high coverage; R_eff starts ~1.1, susceptibles accumulate
        "hepatitis_a": 0.50,   # natural immunity only, no routine vaccination
        "pertussis": 0.85,     # moderate DTP coverage, waning immunity
        "diphtheria": 0.95,    # Soviet-era universal DTP + 1990s epidemic natural boosting
        "cholera": 0.05,       # minimal natural immunity; no prior vaccination
        "polio": 0.70,         # moderate from historical OPV campaigns, but waning
    }

    # --- Annual case importation (prevents stochastic extinction) ---
    # Measles: year-specific to reflect 2017-2019 European outbreak spillover
    ANNUAL_IMPORTATION = {
        "measles": {
            2014: 2, 2015: 3, 2016: 5,
            2017: 500, 2018: 300, 2019: 50,   # European outbreak spillover
            2020: 2, 2021: 1,                   # COVID border restrictions
            2022: 10, 2023: 20, 2024: 30, 2025: 40, 2026: 50,
        },
        "hepatitis_a": 20,
        "pertussis": 15,
        "diphtheria": 2,
        "cholera": 1,
        "polio": 1,
    }

    base_immunity = INITIAL_IMMUNITY[disease_key]

    I0 = initial_infected
    E0 = I0 * 2'''

code = code.replace(old_immunity, new_immunity)

# Fix the yearly loop: remove birth double-counting, add importation
old_yearly = '''        vax_key = disease["vaccine_key"]
        if vax_key and vax_key in VACCINATION:
            coverage = VACCINATION[vax_key].get(year, 90) / 100.0
            # Annual birth cohort entering susceptible pool
            birth_cohort = population * BIRTH_RATE * 365
            unvaccinated = birth_cohort * (1 - coverage)
            vaccinated = birth_cohort * coverage
            S += unvaccinated
            R += vaccinated
        else:
            # No routine vaccination: all newborns enter S
            birth_cohort = population * BIRTH_RATE * 365
            S += birth_cohort

        N = population'''

new_yearly = '''        # --- Annual importation seeding ---
        imp = ANNUAL_IMPORTATION.get(disease_key, 1)
        if isinstance(imp, dict):
            annual_imports = imp.get(year, 5)
        else:
            annual_imports = imp
        I = max(I, annual_imports)

        # --- Vaccination adjustment ---
        # NOTE: ODE already adds mu*N births → S continuously.
        # Here we only SUBTRACT vaccinated fraction from S → R.
        # This avoids double-counting births.
        vax_key = disease["vaccine_key"]
        if vax_key and vax_key in VACCINATION:
            coverage = VACCINATION[vax_key].get(year, 90) / 100.0
            birth_cohort = population * BIRTH_RATE * 365
            vaccinated = birth_cohort * coverage
            S -= vaccinated
            R += vaccinated
            S = max(S, 0)
        # else: no vaccination — ODE births all stay in S (correct)

        N = population'''

code = code.replace(old_yearly, new_yearly)

# ═══════════════════════════════════════════════════════════
# FIX 3: sensitivity_analysis — same fixes
# ═══════════════════════════════════════════════════════════

# Fix INIT_IMM in sensitivity_analysis
code = code.replace(
    'INIT_IMM = {"measles": 0.93, "hepatitis_a": 0.50, "pertussis": 0.75, "diphtheria": 0.80, "cholera": 0.05, "polio": 0.70}',
    'INIT_IMM = {"measles": 0.93, "hepatitis_a": 0.50, "pertussis": 0.85, "diphtheria": 0.95, "cholera": 0.05, "polio": 0.70}'
)

# ═══════════════════════════════════════════════════════════
# FIX 4: calibrate_measles — use initial_infected=1
# ═══════════════════════════════════════════════════════════
code = code.replace(
    'df = run_simulation("measles", years, POP_2024, initial_infected=10)',
    'df = run_simulation("measles", years, POP_2024, initial_infected=1)'
)

# ═══════════════════════════════════════════════════════════
# Write patched file
# ═══════════════════════════════════════════════════════════
with open(FILE, "w") as f:
    f.write(code)

print("✓ Patched scripts/seir_model.py")
print()
print("Changes applied:")
print("  1. Cholera R₀: 2.5 → 1.5 (effective R₀ with water infrastructure)")
print("  2. Diphtheria initial immunity: 0.80 → 0.95 (Soviet-era vaccination)")
print("  3. Pertussis initial immunity: 0.75 → 0.85")
print("  4. Birth double-counting FIX: yearly loop now only subtracts vaccinated")
print("  5. Annual importation added (measles year-specific for European outbreak)")
print("  6. Calibration initial_infected: 10 → 1")
print()
print("Now run:  python scripts/seir_model.py")
