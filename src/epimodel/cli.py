"""Command-line entry point: ``epimodel <command>``.

Commands run in dependency order for ``all``: seir -> ml-classical ->
ml-advanced -> forecast. ``explore`` and ``pdf`` are independent data
exploration scripts (``explore`` needs external CSVs in ``data/``).
"""

import argparse
import importlib
import runpy
import sys

# command -> (module, help, kind). "main" modules expose main(); "main"
# modules run their analysis at import time and are executed via runpy.
COMMANDS = {
    "seir": (
        "epimodel.pipelines.seir",
        "Run SEIR simulations, scenarios, sensitivity, calibration",
        "main",
    ),
    "ml-classical": (
        "epimodel.pipelines.ml_classical",
        "Per-disease ML models trained on SEIR output",
        "main",
    ),
    "ml-advanced": (
        "epimodel.pipelines.ml_advanced",
        "Pooled GB / Ridge models, SHAP, partial dependence",
        "main",
    ),
    "forecast": (
        "epimodel.pipelines.forecast",
        "Scenario forecasts 2027-2035 and combined risk",
        "main",
    ),
    "waning-sensitivity": (
        "epimodel.pipelines.waning_sensitivity",
        "Sensitivity of SEIRS and ML results to the waning-immunity assumption",
        "main",
    ),
    "explore": ("epimodel.data.exploration", "Exploratory analysis of COVID/SSA data", "main"),
    "pdf": ("epimodel.data.pdf_sources", "Tables and plots from PDF-sourced data", "main"),
}
PIPELINE = ["seir", "ml-classical", "ml-advanced", "forecast", "waning-sensitivity"]


def _run(name):
    module, _, kind = COMMANDS[name]
    if kind == "main":
        importlib.import_module(module).main()
    else:
        runpy.run_module(module, run_name="__main__")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="epimodel", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lang",
        choices=["uk", "en"],
        default="uk",
        help="figure language: 'uk' (default) or 'en' (writes <name>_en.png at 300 dpi)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_, _) in COMMANDS.items():
        sub.add_parser(name, help=help_)
    sub.add_parser("all", help="Run the full pipeline: " + " -> ".join(PIPELINE))
    args = parser.parse_args(argv)
    if args.lang == "en":
        from epimodel.plotting import i18n

        i18n.install()
    for name in PIPELINE if args.command == "all" else [args.command]:
        _run(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
