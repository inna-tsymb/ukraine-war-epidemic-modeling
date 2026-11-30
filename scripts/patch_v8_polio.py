#!/usr/bin/env python3
"""
Patch v8: Fix polio — realistic initial immunity and war-related importation.
  - initial_immunity: 0.70 → 0.95 (Ukraine had decades of OPV/IPV)
  - importation: increase during war years (conflict-related seeding)
  - Also increase importation for war period (2022+) to reflect
    disrupted surveillance and cross-border movement
"""
import re

FILE = "scripts/seir_model.py"
with open(FILE, "r") as f:
    code = f.read()

changes = []

# ═══════════════════════════════════════════════════════════
# 1. INITIAL_IMMUNITY: polio 0.70 → 0.95
# ═══════════════════════════════════════════════════════════
code = code.replace(
    '"polio": 0.70',
    '"polio": 0.95'
)
changes.append("Polio initial_immunity: 0.70 → 0.95")

# Also update sensitivity_analysis INIT_IMM if present
code = code.replace(
    '"polio": 0.70,',
    '"polio": 0.95,'
)

# ═══════════════════════════════════════════════════════════
# 2. ANNUAL_IMPORTATION: increase polio during war
#    Currently flat at 1. Change to year-specific:
#    pre-war: 1, COVID: 0, invasion: 3, war: 2-5
# ═══════════════════════════════════════════════════════════
# Find the polio importation entry and make it year-specific
old_polio_import = '"polio": 1,'
new_polio_import = '''"polio": {
            2014: 1, 2015: 1, 2016: 1, 2017: 1, 2018: 1, 2019: 1,
            2020: 0, 2021: 2,   # 2021: actual cVDPV2 outbreak
            2022: 5, 2023: 3, 2024: 3, 2025: 4, 2026: 4,
        },'''

if old_polio_import in code:
    code = code.replace(old_polio_import, new_polio_import, 1)
    changes.append("Polio importation: year-specific (increased during war)")

# ═══════════════════════════════════════════════════════════
with open(FILE, "w") as f:
    f.write(code)

print("=" * 60)
for c in changes:
    print(f"  ✓ {c}")
print("\nRun:  python scripts/seir_model.py && python scripts/ml_forecast.py")
