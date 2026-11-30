#!/usr/bin/env python3
"""
Patch v3 — final fixes:
1. REPLACE existing ANNUAL_IMPORTATION with year-specific measles dict
2. Add baseline_infra_factor to diphtheria (0.5) and pertussis (0.5)
3. Generalize beta computation to use infra factor for all diseases

Run from project root:
  python patch_seir_v3.py
  python scripts/seir_model.py
"""
import re

FILE = "scripts/seir_model.py"

with open(FILE, "r") as f:
    code = f.read()

changes = []

# ═══════════════════════════════════════════════════════════
# 1. REPLACE ANNUAL_IMPORTATION dict (not skip!)
# ═══════════════════════════════════════════════════════════

# Find existing ANNUAL_IMPORTATION block and replace it entirely
# Pattern: ANNUAL_IMPORTATION = { ... } (may span multiple lines)
ann_pattern = re.compile(
    r'    ANNUAL_IMPORTATION\s*=\s*\{[^}]*(?:\{[^}]*\}[^}]*)*\}',
    re.DOTALL
)

new_annual = '''    ANNUAL_IMPORTATION = {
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
    }'''

match = ann_pattern.search(code)
if match:
    code = code[:match.start()] + new_annual + code[match.end():]
    changes.append("ANNUAL_IMPORTATION replaced with year-specific measles dict")
else:
    changes.append("⚠ ANNUAL_IMPORTATION not found")

# ═══════════════════════════════════════════════════════════
# 2. Add baseline_infra_factor to disease dicts
#    Generalizes baseline_wash_factor concept
# ═══════════════════════════════════════════════════════════

# Rename existing baseline_wash_factor to baseline_infra_factor in cholera
code = code.replace("baseline_wash_factor", "baseline_infra_factor")
changes.append("Renamed baseline_wash_factor → baseline_infra_factor")

# Add to diphtheria (if not present)
if '"diphtheria"' in code and 'diphtheria' not in []:
    # Find diphtheria dict closing
    diph_pattern = re.compile(
        r'("diphtheria":\s*\{[^}]*"waning_years":\s*\d+\s*,\s*#[^\n]*\n)'
        r'(\s*\})',
    )
    m = diph_pattern.search(code)
    if m and "baseline_infra_factor" not in m.group(0):
        insert = m.group(1) + '        "baseline_infra_factor": 0.5,  # modern hygiene + partial cell-mediated immunity\n' + m.group(2)
        code = code[:m.start()] + insert + code[m.end():]
        changes.append("Diphtheria: baseline_infra_factor = 0.5")

# Add to pertussis
pert_pattern = re.compile(
    r'("pertussis":\s*\{[^}]*"waning_years":\s*\d+\s*,\s*#[^\n]*\n)'
    r'(\s*\})',
)
m = pert_pattern.search(code)
if m and "baseline_infra_factor" not in m.group(0):
    insert = m.group(1) + '        "baseline_infra_factor": 0.6,  # partial reduction from hygiene + subclinical boosting\n' + m.group(2)
    code = code[:m.start()] + insert + code[m.end():]
    changes.append("Pertussis: baseline_infra_factor = 0.6")

# Add to hepatitis_a
hepa_pattern = re.compile(
    r'("hepatitis_a":\s*\{[^}]*"waning_years":\s*\w+\s*,\s*#[^\n]*\n)'
    r'(\s*\})',
)
m = hepa_pattern.search(code)
if m and "baseline_infra_factor" not in m.group(0):
    insert = m.group(1) + '        "baseline_infra_factor": 0.4,  # modern sanitation reduces fecal-oral transmission\n' + m.group(2)
    code = code[:m.start()] + insert + code[m.end():]
    changes.append("Hepatitis A: baseline_infra_factor = 0.4")

# ═══════════════════════════════════════════════════════════
# 3. Update compute_effective_params to use baseline_infra_factor
#    (may already use it from v2 patch, just ensure naming is right)
# ═══════════════════════════════════════════════════════════

# Check if the beta computation already includes the factor
if "wash_baseline" in code:
    # v2 already patched it — just rename
    code = code.replace("wash_baseline", "infra_baseline")
    changes.append("Renamed wash_baseline → infra_baseline in compute_effective_params")
elif "infra_baseline" not in code:
    # Need to insert the baseline factor into beta computation
    # Find: beta_eff = beta_base * ...
    beta_line = re.search(r'(    beta_eff\s*=\s*beta_base\s*\*)', code)
    if beta_line:
        new_line = """    # Baseline infrastructure factor: reduces effective β for diseases
    # controlled by modern infrastructure (sanitation, hygiene, healthcare)
    infra_baseline = disease.get("baseline_infra_factor", 1.0)
    beta_eff = beta_base * infra_baseline *"""
        code = code[:beta_line.start()] + new_line + code[beta_line.end():]
        changes.append("Added infra_baseline to beta_eff formula")

# ═══════════════════════════════════════════════════════════
# 4. Update pertussis initial immunity in both locations
# ═══════════════════════════════════════════════════════════

# Main INITIAL_IMMUNITY
code = re.sub(
    r'("pertussis":\s*)0\.\d+(\s*,\s*#.*(?:DTP|moderate|waning))',
    r'\g<1>0.90\2',
    code
)

# INIT_IMM in sensitivity
code = re.sub(
    r'(INIT_IMM\s*=\s*\{[^}]*"pertussis":\s*)0\.\d+',
    r'\g<1>0.90',
    code
)
changes.append("Pertussis initial immunity → 0.90")

# ═══════════════════════════════════════════════════════════
# Write
# ═══════════════════════════════════════════════════════════

with open(FILE, "w") as f:
    f.write(code)

print("═" * 60)
print("Patch v3 applied:")
for c in changes:
    print(f"  ✓ {c}")
print()
print("Expected results after running scripts/seir_model.py:")
print("  Cholera:    R_eff < 1 pre-war (φ=0.3) → near-zero cases")
print("  Diphtheria: R_eff < 1 pre-war (φ=0.5) → low cases, risk in extreme conflict")
print("  Pertussis:  R_eff < 1 initially (φ=0.6, imm=0.90) → moderate rise with waning")
print("  Hepatitis A: R_eff < 1 pre-war (φ=0.4) → war-driven increase")
print("  Measles:    500 imports 2017 → matches 2017-2019 outbreak")
print()
print("Run:  python scripts/seir_model.py")
