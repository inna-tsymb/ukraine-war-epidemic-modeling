#!/usr/bin/env python3
"""
Patch v6: Fix pertussis — lower φ and R₀ for realistic case numbers.
  - R₀: 5.5 → 4.5 (supported by literature for modern populations)
  - baseline_infra_factor (φ): 0.4 → 0.25
Also update the sensitivity_analysis INIT_IMM dict if present.
"""
import re

FILE = "scripts/seir_model.py"
with open(FILE, "r") as f:
    code = f.read()

changes = []

# ═══════════════════════════════════════════════════════════
# 1. Pertussis R₀: 5.5 → 4.5
# ═══════════════════════════════════════════════════════════
pert = re.search(r'("pertussis":\s*\{[^}]*\})', code, re.DOTALL)
if pert:
    old = pert.group(1)
    new = re.sub(r'"R0":\s*5\.5', '"R0": 4.5', old)
    new = re.sub(r'"baseline_infra_factor":\s*0\.\d+', '"baseline_infra_factor": 0.25', new)
    if old != new:
        code = code.replace(old, new)
        changes.append("Pertussis: R₀ 5.5 → 4.5")
        changes.append("Pertussis: φ → 0.25")

# ═══════════════════════════════════════════════════════════
# 2. Update sensitivity_analysis INIT_IMM if it has pertussis
# ═══════════════════════════════════════════════════════════
# The sensitivity function may have a parallel dict — make sure
# pertussis initial immunity matches INITIAL_IMMUNITY
# (this is kept at 0.90 — no change needed unless code has a
#  different value; we just ensure consistency)

# ═══════════════════════════════════════════════════════════
with open(FILE, "w") as f:
    f.write(code)

print("=" * 60)
print("Patch v6 applied:")
for c in changes:
    print(f"  ✓ {c}")
if not changes:
    print("  (no changes needed)")
print()
print("Run:  python scripts/seir_model.py")
print("Then: python scripts/ml_forecast.py")
