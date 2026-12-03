# ukraine-war-epidemic-modeling

SEIR + ML modeling of how war-related infrastructure destruction affects
epidemic risk in Ukraine (measles, hepatitis A, pertussis, diphtheria, cholera, polio).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # add ".[shap]" for SHAP plots
```

## Run

Run from the project root; results go to `data/` (CSVs) and `outputs/` (plots).
Set `EPIMODEL_HOME` to use a different root.

| Command | What it does |
|---|---|
| `epimodel seir` | SEIR simulations, intervention scenarios, sensitivity, calibration |
| `epimodel ml-classical` | Per-disease ML models trained on SEIR output |
| `epimodel ml-advanced` | Pooled GB/Ridge models, SHAP, partial dependence |
| `epimodel forecast` | Scenario forecasts 2027–2035, combined/pairwise risk |
| `epimodel explore` | Exploratory analysis of COVID/SSA data (needs input CSVs in `data/`) |
| `epimodel pdf` | Tables and plots from PDF-sourced figures |
| `epimodel --lang en <command>` | Same, but figures are saved in English as `<name>_en.png` (300 dpi, colour-blind-safe palette); the Ukrainian `<name>.png` files are untouched |
| `epimodel waning-sensitivity` | Re-runs forecasts, history and ML with shorter immunity (pertussis 8, diphtheria 10, cholera 3 years) and compares with the main analysis (25 / 25 / 5) |
| `epimodel all` | `seir → ml-classical → ml-advanced → forecast → waning-sensitivity` |

## Layout

Dependencies point one way: `params → seir → ml → plotting → pipelines → cli`.
Compute modules never import matplotlib.

```
src/epimodel/
  paths.py        # OUT / DATA locations
  params.py       # disease, vaccination, displacement, WASH, observed-case tables (data only)
  scenarios.py    # HIST_YEARS, FORECAST_YEARS and the single SCENARIOS definition
  seir.py         # ODE, effective parameters, simulation, sensitivity, calibration
  ml/             # features.py, classical.py, advanced.py, forecast.py (compute only)
  plotting/       # style.py (rcParams, palettes) + plot functions per stage
  pipelines/      # one main() per CLI command; wires compute + plotting
  data/           # exploration.py, pdf_sources.py (standalone exploratory scripts)
  cli.py          # `epimodel` entry point
tests/            # pytest suite (python -m pytest)
```

## Development

```bash
pip install -e ".[dev]"
pytest -m "not golden"      # fast unit tests (~5 s)
pytest                      # + golden regression: runs the whole pipeline (~1 min)
ruff check src tests
```

`tests/golden/` holds reference results (tables plus a per-year digest of the daily
simulations) that the full pipeline must reproduce to rtol 1e-6. They were verified identical to
the output of the original pre-refactor scripts. After an *intentional* change to model output:

```bash
python tests/regenerate_golden.py   # then review `git diff tests/golden` before committing
```

## Reproducibility

- All dependencies are pinned in `constraints.txt` (`pip install -c constraints.txt ".[dev,shap]"`);
  BLAS/OpenMP are forced to one thread (`epimodel/__init__.py`) and every model uses `random_state=42`
  (Monte Carlo: `default_rng(42)`).
- SEIR, Ridge and the training tables are identical across platforms (to 1e-6). Gradient Boosting
  results are not bit-identical across CPU architectures (near-tied splits on 13-78 rows), so the
  **canonical run is the GitHub Actions job on `ubuntu-latest`, Python 3.12** (CPU model is logged). It uploads
  `canonical-results` (metrics, forecast summaries, English figures) and `golden-candidate` artifacts.
- Golden tests compare deterministic tables at rtol 1e-6. Gradient Boosting tables only need matching
  structure and R² within 0.1, because their exact values vary with the CPU, even between CI runners.
  The manuscript's Gradient Boosting numbers come from one recorded run: GitHub Actions run 47070591088
  (ubuntu-latest, Python 3.12), whose artifacts are the current golden references.
- To adopt a new canonical reference: download `golden-candidate` from the CI run, copy it into
  `tests/golden/`, and commit.
