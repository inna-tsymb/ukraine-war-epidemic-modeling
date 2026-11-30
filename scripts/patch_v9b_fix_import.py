#!/usr/bin/env python3
"""
Patch v9b: Fix import error — INITIAL_IMMUNITY doesn't exist in seir_model.py.
Replace import with inline dict that matches seir_model.py values.
"""
from pathlib import Path

ml_file = None
for p in [Path("scripts/ml_forecast.py"),
          Path.home() / "projects" / "projects" / "ukraine-war-epidemic-modeling" / "scripts" / "ml_forecast.py"]:
    if p.exists():
        ml_file = p
        break

if ml_file is None:
    print("ERROR: ml_forecast.py not found")
    exit(1)

code = ml_file.read_text()

# Remove INITIAL_IMMUNITY from import
code = code.replace(
    """from seir_model import (
    DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
    WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
    INITIAL_IMMUNITY,
    run_simulation, compute_effective_params
)""",
    """from seir_model import (
    DISEASES, POP_2024, DISPLACEMENT, HEALTHCARE_DISRUPTION,
    WASH_DEFICIT, VACCINATION, REPORTING_FRACTION,
    run_simulation, compute_effective_params
)

# Must match INITIAL_IMMUNITY in seir_model.py
INITIAL_IMMUNITY = {
    "measles": 0.945,
    "hepatitis_a": 0.50,
    "pertussis": 0.90,
    "diphtheria": 0.95,
    "cholera": 0.05,
    "polio": 0.95,
}"""
)

ml_file.write_text(code)
print("✓ Fixed: replaced import with inline INITIAL_IMMUNITY dict")
print("\nRun:  python scripts/ml_forecast.py")
