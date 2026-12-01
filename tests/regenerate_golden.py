"""Regenerate golden reference files after an *intentional* change to model output.

    python tests/regenerate_golden.py

Review the resulting `git diff tests/golden` before committing it.
"""

import shutil
import tempfile
from pathlib import Path

from golden_support import (
    DIGEST,
    GOLDEN,
    PLATFORM_FILE,
    TABLES,
    current_platform,
    run_pipeline,
    simulation_digest,
)

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        data = run_pipeline(Path(tmp))
        GOLDEN.mkdir(exist_ok=True)
        for name in TABLES:
            shutil.copy(data / f"{name}.csv", GOLDEN / f"{name}.csv")
        simulation_digest(data).to_csv(GOLDEN / DIGEST, index=False)
        PLATFORM_FILE.write_text(current_platform() + "\n")
    print(f"Wrote {len(TABLES) + 1} files to {GOLDEN}")
