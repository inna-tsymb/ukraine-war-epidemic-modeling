#!/usr/bin/env python3
"""
Patch v7: Pertussis — middle ground between v5 (too high) and v6 (too low).
  - R₀: 4.5 → 5.0
  - φ: 0.25 → 0.35
Target: ~20-50K reported over 2027-2035 baseline
"""
import re

FILE = "scripts/seir_model.py"
with open(FILE, "r") as f:
    code = f.read()

changes = []

pert = re.search(r'("pertussis":\s*\{[^}]*\})', code, re.DOTALL)
if pert:
    old = pert.group(1)
    new = re.sub(r'"R0":\s*[\d.]+', '"R0": 5.0', old)
    new = re.sub(r'"baseline_infra_factor":\s*[\d.]+', '"baseline_infra_factor": 0.35', new)
    if old != new:
        code = code.replace(old, new)
        changes.append("Pertussis: R₀ → 5.0")
        changes.append("Pertussis: φ → 0.35")

with open(FILE, "w") as f:
    f.write(code)

print("=" * 60)
for c in changes:
    print(f"  ✓ {c}")
print("\nRun:  python scripts/seir_model.py && python scripts/ml_forecast.py")
