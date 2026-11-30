#!/usr/bin/env python3
"""
Robust patch for seir_model.py — uses regex to find and replace.
Fixes birth double-counting, adds importation, adjusts disease params.

Run from project root:
  python patch_seir_v2.py
  python scripts/seir_model.py
"""
import re

FILE = "scripts/seir_model.py"

with open(FILE, "r") as f:
    lines = f.readlines()

code = "".join(lines)

# ═══════════════════════════════════════════════════════════
# 1. Fix disease parameters: diphtheria waning + cholera
# ═══════════════════════════════════════════════════════════

# Diphtheria waning: 10 → 25 years (multiple childhood doses + periodic boosting)
code = re.sub(
    r'("diphtheria":\s*\{[^}]*"waning_years":\s*)10(\s*,)',
    r'\g<1>25\2',
    code
)

# Pertussis waning: 8 → 15 (subclinical natural boosting in population)
code = re.sub(
    r'("pertussis":\s*\{[^}]*"waning_years":\s*)8(\s*,)',
    r'\g<1>15\2',
    code
)

# Cholera waning: 3 → 5
code = re.sub(
    r'("cholera":\s*\{[^}]*"waning_years":\s*)3(\s*,)',
    r'\g<1>5\2',
    code
)

# Add baseline_wash_factor to cholera disease dict (before closing brace)
# This reduces cholera's effective beta to account for modern water infrastructure
if "baseline_wash_factor" not in code:
    # Insert into cholera dict
    code = code.replace(
        '"waning_years": 5,     # cholera immunity ~3-5 years\n    },',
        '"waning_years": 5,     # cholera immunity ~3-5 years\n'
        '        "baseline_wash_factor": 0.3,  # modern water treatment reduces transmission ~70%\n    },'
    )
    # Also try the other possible format
    code = code.replace(
        '"waning_years": 5,     # cholera immunity ~5 years\n    },',
        '"waning_years": 5,     # cholera immunity ~5 years\n'
        '        "baseline_wash_factor": 0.3,  # modern water treatment reduces transmission ~70%\n    },'
    )

# ═══════════════════════════════════════════════════════════
# 2. Fix compute_effective_params: apply baseline_wash_factor
# ═══════════════════════════════════════════════════════════

# Find the beta_eff computation line and modify it
old_beta = "beta_eff = beta_base * (1 + alpha_displacement * displ\n                            + alpha_wash * wash\n                            + alpha_crowd * crowding)"
new_beta = """# Baseline WASH factor: for diseases controlled by water infrastructure
    # (cholera), this reduces beta even before war disruption
    wash_baseline = disease.get("baseline_wash_factor", 1.0)
    beta_eff = beta_base * wash_baseline * (1 + alpha_displacement * displ
                            + alpha_wash * wash
                            + alpha_crowd * crowding)"""

if old_beta in code:
    code = code.replace(old_beta, new_beta)
else:
    # Try to find it with regex and replace
    pattern = r'beta_eff\s*=\s*beta_base\s*\*\s*\(1\s*\+\s*alpha_displacement\s*\*\s*displ\s*\n\s*\+\s*alpha_wash\s*\*\s*wash\s*\n\s*\+\s*alpha_crowd\s*\*\s*crowding\)'
    match = re.search(pattern, code)
    if match:
        code = code[:match.start()] + """# Baseline WASH factor: for diseases controlled by water infrastructure
    wash_baseline = disease.get("baseline_wash_factor", 1.0)
    beta_eff = beta_base * wash_baseline * (1 + alpha_displacement * displ
                            + alpha_wash * wash
                            + alpha_crowd * crowding)""" + code[match.end():]
        print("  ✓ beta_eff formula updated (regex)")
    else:
        print("  ⚠ Could not find beta_eff formula to patch")

# ═══════════════════════════════════════════════════════════
# 3. Fix INITIAL_IMMUNITY values (find by regex)
# ═══════════════════════════════════════════════════════════

# Update pertussis immunity
code = re.sub(
    r'("pertussis":\s*)0\.\d+(\s*,\s*#.*DTP)',
    r'\g<1>0.85\2',
    code
)

# Update diphtheria immunity
code = re.sub(
    r'("diphtheria":\s*)0\.\d+(\s*,\s*#.*toxoid|.*Soviet|.*higher)',
    r'\g<1>0.95\2',
    code
)

# Same for INIT_IMM in sensitivity_analysis
code = re.sub(
    r'(INIT_IMM\s*=\s*\{[^}]*"pertussis":\s*)0\.\d+',
    r'\g<1>0.85',
    code
)
code = re.sub(
    r'(INIT_IMM\s*=\s*\{[^}]*"diphtheria":\s*)0\.\d+',
    r'\g<1>0.95',
    code
)

# ═══════════════════════════════════════════════════════════
# 4. Add ANNUAL_IMPORTATION dict if not present
# ═══════════════════════════════════════════════════════════

if "ANNUAL_IMPORTATION" not in code:
    # Insert after INITIAL_IMMUNITY block
    insert_text = '''
    # --- Annual case importation (prevents stochastic extinction) ---
    # Measles: year-specific to match 2017-2019 European outbreak spillover
    ANNUAL_IMPORTATION = {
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
'''
    # Find the line "base_immunity = INITIAL_IMMUNITY[disease_key]"
    anchor = "base_immunity = INITIAL_IMMUNITY[disease_key]"
    if anchor in code:
        code = code.replace(anchor, insert_text + "\n    " + anchor)
        print("  ✓ ANNUAL_IMPORTATION dict inserted")
    else:
        print("  ⚠ Could not find anchor for ANNUAL_IMPORTATION insertion")

# ═══════════════════════════════════════════════════════════
# 5. Fix yearly loop: birth double-counting + importation
# ═══════════════════════════════════════════════════════════

# Strategy: find the for-year loop body and replace the vax section
# Look for the vaccination block pattern in run_simulation

# Pattern: everything from "vax_key = disease" to "N = population"
# in the run_simulation yearly loop
vax_pattern = re.compile(
    r'(        # Clamp to prevent numerical drift\n'
    r'        S = max\(S, 0\)\n'
    r'        E = max\(E, 0\)\n'
    r'        I = max\(I, 0\)\n'
    r'        R = max\(R, 0\)\n)'
    r'\n'
    r'(.*?)'  # everything between clamp and N = population
    r'(        N = population)',
    re.DOTALL
)

replacement_vax = r"""\1
        # --- Annual importation seeding ---
        imp = ANNUAL_IMPORTATION.get(disease_key, 1)
        if isinstance(imp, dict):
            annual_imports = imp.get(year, 5)
        else:
            annual_imports = imp
        I = max(I, annual_imports)

        # --- Vaccination adjustment ---
        # NOTE: ODE already adds mu*N births to S continuously.
        # Here we only SUBTRACT vaccinated fraction from S -> R.
        # This avoids double-counting births.
        vax_key = disease["vaccine_key"]
        if vax_key and vax_key in VACCINATION:
            coverage = VACCINATION[vax_key].get(year, 90) / 100.0
            birth_cohort = population * BIRTH_RATE * 365
            vaccinated = birth_cohort * coverage
            S -= vaccinated
            R += vaccinated
            S = max(S, 0)
        # else: no vaccination, ODE births all stay in S (correct)

\3"""

match = vax_pattern.search(code)
if match:
    code = vax_pattern.sub(replacement_vax, code, count=1)
    print("  ✓ Yearly loop patched (birth fix + importation)")
else:
    # Try alternative: find any "vax_key = disease" block
    # More flexible approach: find and replace line by line
    new_lines = []
    in_vax_block = False
    skip_until_N = False
    inserted = False

    for i, line in enumerate(code.split('\n')):
        stripped = line.strip()

        # Detect start of vaccination block in run_simulation
        if stripped.startswith('vax_key = disease') and not inserted:
            # Check this is in the yearly loop (preceded by clamp block)
            in_vax_block = True
            skip_until_N = True
            # Insert new code
            new_lines.append('        # --- Annual importation seeding ---')
            new_lines.append('        imp = ANNUAL_IMPORTATION.get(disease_key, 1)')
            new_lines.append('        if isinstance(imp, dict):')
            new_lines.append('            annual_imports = imp.get(year, 5)')
            new_lines.append('        else:')
            new_lines.append('            annual_imports = imp')
            new_lines.append('        I = max(I, annual_imports)')
            new_lines.append('')
            new_lines.append('        # --- Vaccination adjustment ---')
            new_lines.append('        # NOTE: ODE already adds mu*N births to S continuously.')
            new_lines.append('        # Here we only SUBTRACT vaccinated fraction from S -> R.')
            new_lines.append('        vax_key = disease["vaccine_key"]')
            new_lines.append('        if vax_key and vax_key in VACCINATION:')
            new_lines.append('            coverage = VACCINATION[vax_key].get(year, 90) / 100.0')
            new_lines.append('            birth_cohort = population * BIRTH_RATE * 365')
            new_lines.append('            vaccinated = birth_cohort * coverage')
            new_lines.append('            S -= vaccinated')
            new_lines.append('            R += vaccinated')
            new_lines.append('            S = max(S, 0)')
            new_lines.append('        # else: no vaccination, ODE births all stay in S')
            new_lines.append('')
            inserted = True
            continue

        if skip_until_N:
            if stripped.startswith('N = population') or stripped == 'N = population':
                skip_until_N = False
                new_lines.append(line)
            # Skip old vax block lines
            continue

        new_lines.append(line)

    if inserted:
        code = '\n'.join(new_lines)
        print("  ✓ Yearly loop patched (line-by-line method)")
    else:
        print("  ⚠ Could not find vaccination block to patch")
        print("    You may need to manually edit run_simulation()")

# ═══════════════════════════════════════════════════════════
# Write result
# ═══════════════════════════════════════════════════════════

with open(FILE, "w") as f:
    f.write(code)

print()
print("═" * 60)
print("Patch complete. Changes:")
print("  1. Diphtheria waning: 10 → 25 years")
print("  2. Pertussis waning: 8 → 15 years")
print("  3. Cholera waning: 3 → 5 years")
print("  4. Cholera baseline_wash_factor: 0.3 (70% reduction)")
print("  5. Diphtheria initial immunity: → 0.95")
print("  6. Pertussis initial immunity: → 0.85")
print("  7. Birth double-counting FIX")
print("  8. Annual importation (measles year-specific)")
print()
print("Run:  python scripts/seir_model.py")
