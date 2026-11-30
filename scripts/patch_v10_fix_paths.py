#!/usr/bin/env python3
"""Fix ml_classical.py paths: outputs should go to project root, not scripts/"""
from pathlib import Path

ml_file = None
for p in [Path("scripts/ml_classical.py"),
          Path.home() / "projects" / "projects" / "ukraine-war-epidemic-modeling" / "scripts" / "ml_classical.py"]:
    if p.exists():
        ml_file = p
        break

if not ml_file:
    print("ERROR: ml_classical.py not found"); exit(1)

code = ml_file.read_text()

code = code.replace(
    'OUT = Path(__file__).parent / "outputs"',
    'OUT = Path(__file__).parent.parent / "outputs"'
)
code = code.replace(
    'DATA = Path(__file__).parent / "data"',
    'DATA = Path(__file__).parent.parent / "data"'
)

ml_file.write_text(code)
print("✓ Fixed paths: outputs/ and data/ now at project root")
print("\nRun:  python scripts/ml_classical.py")
