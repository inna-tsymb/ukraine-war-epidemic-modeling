#!/usr/bin/env python3
"""Fix: repair broken ANNUAL_IMPORTATION + insert CATCH_UP_VACCINATION correctly."""
import re

FILE = "scripts/seir_model.py"
with open(FILE, "r") as f:
    code = f.read()

# Remove the broken block (lines 357-376) and replace with correct version
old_broken = '''    ANNUAL_IMPORTATION = {
        "measles": {
            2014: 2, 2015: 3, 2016: 5,
            2017: 500, 2018: 300, 2019: 50,
            2020: 2, 2021: 1,
            2022: 10, 2023: 20, 2024: 30, 2025: 40, 2026: 50,
        }

    # Catch-up vaccination campaigns (fraction of current S moved to R)
    # Ukraine 2018-2019: ~5M supplementary doses after 2017 outbreak
    CATCH_UP_VACCINATION = {
        "measles": {2018: 0.50, 2019: 0.30},  # 50% then 30% of susceptibles vaccinated
    }
,
        "hepatitis_a": 20,
        "pertussis": 15,
        "diphtheria": 2,
        "cholera": 1,
        "polio": 1,
    }'''

new_fixed = '''    ANNUAL_IMPORTATION = {
        "measles": {
            2014: 2, 2015: 3, 2016: 5,
            2017: 500, 2018: 300, 2019: 50,
            2020: 2, 2021: 1,
            2022: 10, 2023: 20, 2024: 30, 2025: 40, 2026: 50,
        },
        "hepatitis_a": 20,
        "pertussis": 15,
        "diphtheria": 2,
        "cholera": 1,
        "polio": 1,
    }

    # Catch-up vaccination campaigns (fraction of current S moved to R)
    # Ukraine 2018-2019: ~5M supplementary doses after 2017 outbreak
    CATCH_UP_VACCINATION = {
        "measles": {2018: 0.50, 2019: 0.30},
    }'''

if old_broken in code:
    code = code.replace(old_broken, new_fixed)
    print("✓ Fixed ANNUAL_IMPORTATION + CATCH_UP_VACCINATION")
else:
    print("⚠ Broken block not found exactly — trying regex")
    # Fallback: find and replace the whole region
    pattern = re.compile(
        r'    ANNUAL_IMPORTATION\s*=\s*\{.*?\n    \}',
        re.DOTALL
    )
    m = pattern.search(code)
    if m:
        code = code[:m.start()] + new_fixed + code[m.end():]
        print("✓ Fixed via regex")

# Now add catch-up logic in yearly loop if not present
if "CATCH_UP_VACCINATION" in code and "catchup_schedule" not in code:
    # Insert catch-up logic AFTER vaccination adjustment, BEFORE importation
    # Find: "# --- Annual importation seeding ---"
    marker = "        # --- Annual importation seeding ---"
    if marker in code:
        catchup_code = '''        # --- Catch-up vaccination (post-outbreak campaigns) ---
        catchup_schedule = CATCH_UP_VACCINATION.get(disease_key, {})
        if isinstance(catchup_schedule, dict) and year in catchup_schedule:
            catchup_frac = catchup_schedule[year]
            catchup_moved = S * catchup_frac
            S = S - catchup_moved
            R = R + catchup_moved

'''
        code = code.replace(marker, catchup_code + marker)
        print("✓ Added catch-up vaccination logic in yearly loop")

with open(FILE, "w") as f:
    f.write(code)

print("\nRun:  python scripts/seir_model.py")
