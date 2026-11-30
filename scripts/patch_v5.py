#!/usr/bin/env python3
"""
Patch v5:
1. Reduce catch-up to 10% in 2019 only (after ODE, not before)
2. Move catch-up logic AFTER ODE integration (end-of-year effect)
3. Lower pertussis waning to 25 years (more conservative)
"""
import re

FILE = "scripts/seir_model.py"
with open(FILE, "r") as f:
    code = f.read()

changes = []

# ═══════════════════════════════════════════════════════════
# 1. Update CATCH_UP_VACCINATION values
# ═══════════════════════════════════════════════════════════
code = code.replace(
    '"measles": {2018: 0.50, 2019: 0.30},',
    '"measles": {2019: 0.10},  # 10% end-of-year; campaign was response to outbreak'
)
changes.append("Catch-up: removed 2018, reduced 2019 to 10%")

# ═══════════════════════════════════════════════════════════
# 2. Move catch-up logic from BEFORE importation to AFTER ODE
#    Currently it's before "# --- Annual importation seeding ---"
#    Move it after "current_state = list(sol[-1])"
# ═══════════════════════════════════════════════════════════

# Remove existing catch-up block (before importation)
catchup_before = '''        # --- Catch-up vaccination (post-outbreak campaigns) ---
        catchup_schedule = CATCH_UP_VACCINATION.get(disease_key, {})
        if isinstance(catchup_schedule, dict) and year in catchup_schedule:
            catchup_frac = catchup_schedule[year]
            catchup_moved = S * catchup_frac
            S = S - catchup_moved
            R = R + catchup_moved

'''

if catchup_before in code:
    code = code.replace(catchup_before, '')
    changes.append("Removed pre-ODE catch-up block")

# Insert catch-up AFTER "current_state = list(sol[-1])"
after_ode = "        current_state = list(sol[-1])"
catchup_after = '''        current_state = list(sol[-1])

        # --- Catch-up vaccination (post-outbreak campaigns, end-of-year) ---
        catchup_schedule = CATCH_UP_VACCINATION.get(disease_key, {})
        if isinstance(catchup_schedule, dict) and year in catchup_schedule:
            catchup_frac = catchup_schedule[year]
            S_end, E_end, I_end, R_end = current_state
            catchup_moved = max(S_end, 0) * catchup_frac
            current_state = [S_end - catchup_moved, E_end, I_end, R_end + catchup_moved]'''

if after_ode in code:
    code = code.replace(after_ode, catchup_after, 1)
    changes.append("Added post-ODE catch-up (end-of-year effect)")

# ═══════════════════════════════════════════════════════════
# 3. Pertussis: waning 20 → 25 years
# ═══════════════════════════════════════════════════════════
pert_section = re.search(r'"pertussis":\s*\{[^}]*\}', code, re.DOTALL)
if pert_section:
    old = pert_section.group()
    new = re.sub(r'"waning_years":\s*20', '"waning_years": 25', old)
    if old != new:
        code = code.replace(old, new)
        changes.append("Pertussis: waning_years 20 → 25")

# ═══════════════════════════════════════════════════════════
with open(FILE, "w") as f:
    f.write(code)

print("=" * 60)
print("Patch v5 applied:")
for c in changes:
    print(f"  ✓ {c}")
print("\nRun:  python scripts/seir_model.py")
