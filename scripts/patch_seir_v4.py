#!/usr/bin/env python3
"""
Patch v4:
1. Pertussis: baseline_infra_factor 0.6 → 0.4, waning_years 15 → 20
2. Measles: catch-up vaccination in 2018-2019 (post-outbreak campaign)

Run:
  python patch_seir_v4.py
  python scripts/seir_model.py
"""
import re

FILE = "scripts/seir_model.py"

with open(FILE, "r") as f:
    code = f.read()

changes = []

# ═══════════════════════════════════════════════════════════
# 1. Pertussis: φ 0.6 → 0.4
# ═══════════════════════════════════════════════════════════
code = code.replace(
    '"baseline_infra_factor": 0.6,  # partial reduction from hygiene + subclinical boosting',
    '"baseline_infra_factor": 0.4,  # hygiene + subclinical boosting + partial cell-mediated immunity'
)
changes.append("Pertussis: baseline_infra_factor 0.6 → 0.4")

# ═══════════════════════════════════════════════════════════
# 2. Pertussis: waning 15 → 20
# ═══════════════════════════════════════════════════════════
# Find waning_years in pertussis block
pert_section = re.search(r'"pertussis":\s*\{[^}]*\}', code, re.DOTALL)
if pert_section:
    old = pert_section.group()
    new = re.sub(r'"waning_years":\s*15', '"waning_years": 20', old)
    if old != new:
        code = code.replace(old, new)
        changes.append("Pertussis: waning_years 15 → 20")

# ═══════════════════════════════════════════════════════════
# 3. Measles catch-up vaccination (2018-2019)
#    After Ukraine's 2017 outbreak, massive catch-up campaigns
#    vaccinated ~5M people in 2018-2019, reaching previously
#    unvaccinated children and adults.
#    Model: move fraction of S → R beyond routine birth cohort
# ═══════════════════════════════════════════════════════════

# Insert CATCH_UP_VACCINATION dict near ANNUAL_IMPORTATION
catchup_dict = '''
    # Catch-up vaccination campaigns (fraction of current S moved to R)
    # Ukraine 2018-2019: ~5M supplementary doses after 2017 outbreak
    CATCH_UP_VACCINATION = {
        "measles": {2018: 0.50, 2019: 0.30},  # 50% then 30% of susceptibles vaccinated
    }
'''

# Insert after ANNUAL_IMPORTATION block
ann_end = re.search(r'(    ANNUAL_IMPORTATION\s*=\s*\{[^}]*(?:\{[^}]*\}[^}]*)*\})', code, re.DOTALL)
if ann_end:
    insert_pos = ann_end.end()
    if "CATCH_UP_VACCINATION" not in code:
        code = code[:insert_pos] + "\n" + catchup_dict + code[insert_pos:]
        changes.append("Added CATCH_UP_VACCINATION dict (measles 2018: 50%, 2019: 30%)")

# Now add catch-up logic in the yearly loop, AFTER vaccination adjustment
# Find the vaccination adjustment block and add catch-up after it
# Look for the line where S is adjusted for vaccination
# Pattern: after "S = max(S - vaccinated, 0)" or similar

# Find the vaccination block end — look for the annual_imports section
catchup_code = '''
            # --- Catch-up vaccination (post-outbreak campaigns) ---
            catchup_schedule = CATCH_UP_VACCINATION.get(disease_key, {})
            if isinstance(catchup_schedule, dict) and year in catchup_schedule:
                catchup_frac = catchup_schedule[year]
                catchup_moved = S * catchup_frac
                S = S - catchup_moved
                R = R + catchup_moved
'''

# Insert before the importation section
import_marker = re.search(r'(            # ---.*[Ii]mport)', code)
if import_marker and "Catch-up vaccination" not in code:
    code = code[:import_marker.start()] + catchup_code + "\n" + code[import_marker.start():]
    changes.append("Added catch-up vaccination logic in yearly loop")

# ═══════════════════════════════════════════════════════════
# Write
# ═══════════════════════════════════════════════════════════

with open(FILE, "w") as f:
    f.write(code)

print("=" * 60)
print("Patch v4 applied:")
for c in changes:
    print(f"  ✓ {c}")
print()
print("Expected effects:")
print("  Pertussis: φ=0.4 + waning 20yr → significantly lower cases")
print("  Measles:   catch-up 2018-19 depletes S pool → outbreak ends naturally")
print()
print("Run:  python scripts/seir_model.py")
