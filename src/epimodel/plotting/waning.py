"""Figure for the waning-immunity sensitivity analysis."""

import matplotlib.pyplot as plt
import numpy as np

from epimodel.paths import OUT
from epimodel.plotting.style import DISEASE_COLORS


def plot_waning_sensitivity(history, forecast):
    """(a) simulated reported cases 2014-2026, (b) baseline total 2027-2035; main vs sensitivity."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5))
    for dk in ("pertussis", "diphtheria"):
        h = history[history["disease"] == dk]
        color = DISEASE_COLORS[dk]
        ax_a.plot(
            h["year"],
            h["reported_main"].clip(lower=0.1),
            color=color,
            lw=2,
            label=f"{dk.capitalize()}: main (25 y)",
        )
        ax_a.plot(
            h["year"],
            h["reported_sensitivity"].clip(lower=0.1),
            color=color,
            lw=2,
            ls="--",
            label=f"{dk.capitalize()}: sensitivity",
        )
    ax_a.set_yscale("log")
    ax_a.set_xlabel("Year")
    ax_a.set_ylabel("Simulated reported cases per year")
    ax_a.set_title("(a) Historical simulation, 2014-2026")
    ax_a.legend(fontsize=8)

    base = forecast[forecast["scenario"] == "baseline"].set_index("disease")
    diseases = list(base.index)
    x = np.arange(len(diseases))
    ax_b.bar(
        x - 0.2,
        base["total_reported_main"].clip(lower=0.1),
        0.4,
        label="Main waning",
        color="#1976D2",
    )
    ax_b.bar(
        x + 0.2,
        base["total_reported_sensitivity"].clip(lower=0.1),
        0.4,
        label="Sensitivity waning (8 / 10 / 3 y)",
        color="#FF9800",
    )
    ax_b.set_xticks(x, [d.capitalize() for d in diseases])
    ax_b.set_yscale("log")
    ax_b.set_ylabel("Total reported cases, 2027-2035 (baseline)")
    ax_b.set_title("(b) Baseline scenario forecast")
    ax_b.legend(fontsize=8)
    plt.suptitle("Sensitivity of the SEIRS results to the duration of immunity", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "waning_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'waning_sensitivity.png'}")
