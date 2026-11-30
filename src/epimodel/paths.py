"""Single source of truth for where inputs and outputs live.

Resolved relative to the current working directory (the project root when you
run ``epimodel ...``), or to ``$EPIMODEL_HOME`` if set.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("EPIMODEL_HOME", Path.cwd()))
OUT = ROOT / "outputs"
DATA = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
