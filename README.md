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
| `epimodel all` | `seir → ml-classical → ml-advanced → forecast` |

## Layout

```
src/epimodel/
  paths.py        # OUT / DATA locations
  seir.py         # parameters, ODE, simulation, calibration, plots
  ml/             # classical.py, advanced.py, forecast.py
  data/           # exploration.py, pdf_sources.py
  cli.py          # `epimodel` entry point
```
