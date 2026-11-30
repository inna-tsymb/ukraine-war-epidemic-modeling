"""Stages must pass data in memory, not through files another stage writes."""

import re
from pathlib import Path

import matplotlib.pyplot as plt

from epimodel.ml.classical import seir_baseline_reference
from epimodel.ml.forecast import generate_forecast_summary
from epimodel.params import DISEASES, POP_2024
from epimodel.plotting.seir import plot_R_eff_timeline
from epimodel.seir import run_simulation

SRC = Path(__file__).parent.parent / "src" / "epimodel"


def test_compute_plotting_and_pipelines_never_read_csv():
    offenders = [
        str(p.relative_to(SRC))
        for sub in ("plotting", "ml", "pipelines")
        for p in (SRC / sub).glob("*.py")
        if re.search(r"read_csv|read_excel", p.read_text())
    ]
    assert offenders == []


def test_r_eff_timeline_uses_in_memory_simulations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no data/ files exist
    sims = {
        dk: run_simulation(dk, list(range(2014, 2027)), POP_2024, initial_infected=10)
        for dk in DISEASES
    }
    plot_R_eff_timeline(sims)
    plt.close("all")


def test_seir_reference_total_matches_forecast_summary():
    summary = generate_forecast_summary()
    base = summary[summary["Scenario"].str.startswith("Базовий")].set_index("Disease")
    for dk, d in DISEASES.items():
        ref = seir_baseline_reference(dk)
        assert ref["total"] == base.loc[d["name"], "Total_reported_2027_2035"]


def test_seir_reference_line_and_total_agree():
    """The plotted SEIR line must be the same forecast as the quoted total."""
    for dk in DISEASES:
        ref = seir_baseline_reference(dk)
        window = ref["yearly"][ref["yearly"].index >= 2027]
        assert abs(window.sum() - ref["total"]) <= 1  # total is truncated to int
