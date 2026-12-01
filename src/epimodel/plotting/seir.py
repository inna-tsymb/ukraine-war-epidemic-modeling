"""Plotting functions for seir."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from epimodel.params import DISEASES, POP_2024
from epimodel.paths import OUT
from epimodel.plotting.style import DISEASE_COLORS
from epimodel.seir import compute_effective_params, run_simulation, sensitivity_analysis


def plot_seir_dynamics(df, disease_key, title_suffix=""):
    """Plot S, E, I, R compartments over time."""
    disease = DISEASES[disease_key]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    years = sorted(df["year"].unique())

    # --- Top panel: I (infected) ---
    ax = axes[0]
    ax.plot(
        df["day"], df["I"], color=DISEASE_COLORS[disease_key], linewidth=1.5, label="Infected (I)"
    )
    ax.set_ylabel("Number of Infected")
    ax.set_title(
        f"{disease['name']} ({disease['name_uk']}): "
        f"SEIR Dynamics {years[0]}-{years[-1]} {title_suffix}"
    )
    ax.legend(loc="upper right")
    ax.yaxis.set_major_formatter(mticker.EngFormatter())

    # Add period shading
    for y in years:
        day_start = (y - years[0]) * 365
        if y <= 2019:
            color, label = "#E3F2FD", "P1"
        elif y <= 2021:
            color, label = "#FFF3E0", "P2"
        elif y == 2022:
            color, label = "#FFEBEE", "P3"
        else:
            color, label = "#F3E5F5", "P4"
        ax.axvspan(day_start, day_start + 365, alpha=0.3, color=color)
        if y in (2014, 2020, 2022, 2023):
            ax.text(
                day_start + 180,
                ax.get_ylim()[1] * 0.9,
                label,
                ha="center",
                fontsize=8,
                color="gray",
            )

    # --- Bottom panel: R_eff ---
    ax2 = axes[1]
    ax2.plot(df["day"], df["R_eff"], color="black", linewidth=1.5)
    ax2.axhline(y=1, color="red", linestyle="--", alpha=0.5, label="R_eff = 1")
    ax2.set_ylabel("R_eff")
    ax2.set_xlabel("Day of Simulation")
    ax2.legend(loc="upper right")

    # X-axis labels as years
    tick_positions = [(y - years[0]) * 365 for y in years]
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)

    plt.tight_layout()
    fname = f"seir_{disease_key}{title_suffix.replace(' ', '_')}.png"
    plt.savefig(OUT / fname, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {OUT / fname}")


def plot_intervention_comparison(df, disease_key):
    """Plot 3 intervention scenarios side by side."""
    disease = DISEASES[disease_key]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {
        "Status quo": "#FF9800",
        "No intervention": "#F44336",
        "Enhanced response": "#4CAF50",
    }

    for intervention, color in colors.items():
        sub = df[df["intervention"] == intervention]
        axes[0].plot(sub["day"], sub["I"], color=color, linewidth=1.5, label=intervention)
        axes[1].plot(
            sub["day"], sub["cumulative_cases"], color=color, linewidth=1.5, label=intervention
        )

    axes[0].set_title(f"{disease['name']}: Active Infections")
    axes[0].set_ylabel("Infected (I)")
    axes[0].set_xlabel("Day")
    axes[0].legend()
    axes[0].yaxis.set_major_formatter(mticker.EngFormatter())

    axes[1].set_title(f"{disease['name']}: Cumulative Cases")
    axes[1].set_ylabel("Cumulative Cases")
    axes[1].set_xlabel("Day")
    axes[1].legend()
    axes[1].yaxis.set_major_formatter(mticker.EngFormatter())

    # Year labels
    years = sorted(df["year"].unique())
    for ax in axes:
        ticks = [(y - years[0]) * 365 for y in years]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(y) for y in years], rotation=45)

    plt.suptitle(f"Intervention Scenario Comparison — {disease['name_uk']}", fontsize=13, y=1.02)
    # Disclaimer: theoretical upper bound
    fig.text(
        0.5,
        -0.04,
        "Note: Theoretical upper bounds from deterministic SEIR without "
        "behavioral adaptation, case isolation, or reporting adjustments.",
        ha="center",
        fontsize=8,
        style="italic",
        color="gray",
    )
    plt.tight_layout()
    fname = f"intervention_{disease_key}.png"
    plt.savefig(OUT / fname, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {OUT / fname}")


def plot_sensitivity(disease_key, param_name, param_label, values):
    """Run and plot sensitivity analysis for one parameter."""
    df = sensitivity_analysis(disease_key, param_name, values)
    disease = DISEASES[disease_key]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(
        df["param_value"], df["R_eff"], "o-", color=DISEASE_COLORS[disease_key], linewidth=2
    )
    axes[0].axhline(y=1, color="red", linestyle="--", alpha=0.5)
    axes[0].set_xlabel(param_label)
    axes[0].set_ylabel("R_eff")
    axes[0].set_title("R_eff sensitivity")

    axes[1].plot(
        df["param_value"],
        df["peak_prevalence"],
        "s-",
        color=DISEASE_COLORS[disease_key],
        linewidth=2,
    )
    axes[1].set_xlabel(param_label)
    axes[1].set_ylabel("Peak Prevalence (%)")
    axes[1].set_title("Peak prevalence sensitivity")

    plt.suptitle(f"{disease['name']}: Sensitivity to {param_label}", fontsize=12, y=1.02)
    plt.tight_layout()
    fname = f"sensitivity_{disease_key}_{param_name}.png"
    plt.savefig(OUT / fname, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {OUT / fname}")
    return df


def plot_R_eff_timeline(simulations):
    """Two-panel: (a) Modified R₀ with war modifiers, (b) True R_eff from simulations.

    ``simulations`` maps disease key -> run_simulation() DataFrame (full period).
    """
    years = list(range(2014, 2027))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    # --- Panel A: Modified R₀ (war modifiers on base R₀) ---
    ax = axes[0]
    for dk, color in DISEASE_COLORS.items():
        r0_mods = []
        for y in years:
            p = compute_effective_params(dk, y)
            r0_mods.append(p["R_eff"])
        ax.plot(
            years, r0_mods, "o-", color=color, linewidth=2, markersize=6, label=DISEASES[dk]["name"]
        )

    ax.axhline(y=1, color="gray", linestyle="--", alpha=0.5)
    ax.axvspan(2020, 2021.99, alpha=0.12, color="orange", label="COVID (P2)")
    ax.axvspan(2022, 2022.99, alpha=0.12, color="red", label="Invasion (P3)")
    ax.axvspan(2023, 2026.99, alpha=0.08, color="purple", label="War (P4)")

    ax.set_ylabel("R₀ modified")
    ax.set_title("(a) Modified R₀ — War Modifiers on Baseline R₀")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    # --- Panel B: True R_eff = R₀_mod × (S/N) from simulation end-of-year ---
    ax2 = axes[1]
    for dk, color in DISEASE_COLORS.items():
        sim = simulations.get(dk)
        if sim is not None:
            yearly_reff = []
            for y in years:
                yr_data = sim[sim["year"] == y]
                if len(yr_data) > 0:
                    # end-of-year true R_eff
                    yearly_reff.append(yr_data["R_eff"].iloc[-1])
                else:
                    yearly_reff.append(np.nan)
            ax2.plot(
                years,
                yearly_reff,
                "s-",
                color=color,
                linewidth=2,
                markersize=6,
                label=DISEASES[dk]["name"],
            )

    ax2.axhline(y=1, color="red", linestyle="--", alpha=0.6, label="Epidemic threshold (R_eff=1)")
    ax2.axvspan(2020, 2021.99, alpha=0.12, color="orange")
    ax2.axvspan(2022, 2022.99, alpha=0.12, color="red")
    ax2.axvspan(2023, 2026.99, alpha=0.08, color="purple")

    ax2.set_xlabel("Year")
    ax2.set_ylabel("True R_eff = R₀_mod × (S/N)")
    ax2.set_title("(b) Effective Reproduction Number (accounting for immunity depletion)")
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "R_eff_timeline_all.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  ✓ Saved {OUT / 'R_eff_timeline_all.png'}")


def plot_national_vs_frontline(disease_key):
    """Compare national average vs frontline oblast dynamics."""
    years = list(range(2014, 2027))
    disease = DISEASES[disease_key]

    df_nat = run_simulation(disease_key, years, POP_2024, scenario="national", initial_infected=10)
    df_front = run_simulation(
        disease_key, years, 3_000_000, scenario="frontline", initial_infected=10
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        df_nat["day"],
        df_nat["I"],
        color=DISEASE_COLORS[disease_key],
        linewidth=1.5,
        label="National average",
    )
    ax.plot(
        df_front["day"],
        df_front["I"],
        color="darkred",
        linewidth=1.5,
        linestyle="--",
        label="Frontline oblasts (Donetska, Khersonska)",
    )

    ax.set_ylabel("Infected (I)")
    ax.set_title(f"{disease['name']} ({disease['name_uk']}): National vs Frontline Oblasts")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.EngFormatter())

    tick_positions = [(y - years[0]) * 365 for y in years]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([str(y) for y in years], rotation=45)

    plt.tight_layout()
    fname = f"national_vs_frontline_{disease_key}.png"
    plt.savefig(OUT / fname, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {OUT / fname}")


def plot_calibration(cal_df):
    """Plot observed vs modeled reported cases."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    years = cal_df["Year"].values
    obs = cal_df["Observed_reported"].values
    mod = cal_df["Modeled_reported_cases"].values

    # --- Panel A: Time series comparison ---
    ax = axes[0]
    ax.bar(years - 0.2, obs, width=0.4, color="#E53935", alpha=0.8, label="Observed (reported)")
    ax.bar(years + 0.2, mod, width=0.4, color="#1E88E5", alpha=0.8, label="Modeled (adjusted)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Reported Cases")
    ax.set_title("(a) Measles: Observed vs Modeled Reported Cases")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.EngFormatter())
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=45, fontsize=8)

    # --- Panel B: Scatter (model vs observed) ---
    ax2 = axes[1]
    mask = (obs > 0) & (~np.isnan(obs.astype(float)))
    ax2.scatter(obs[mask], mod[mask], color="#E53935", s=60, zorder=3)
    for i, y in enumerate(years):
        if mask[i]:
            ax2.annotate(
                str(y), (obs[i], mod[i]), fontsize=7, xytext=(5, 5), textcoords="offset points"
            )

    # Perfect fit line
    max_val = max(np.max(obs[mask]), np.max(mod[mask]))
    ax2.plot([0, max_val], [0, max_val], "k--", alpha=0.5, label="Perfect fit (1:1)")
    ax2.set_xlabel("Observed Reported Cases")
    ax2.set_ylabel("Modeled Reported Cases")
    ax2.set_title("(b) Model Validation Scatter")
    ax2.legend()
    ax2.yaxis.set_major_formatter(mticker.EngFormatter())
    ax2.xaxis.set_major_formatter(mticker.EngFormatter())

    plt.suptitle(
        f"Measles Model Calibration — Reporting Fraction = "
        f"{cal_df['Reporting_fraction'].iloc[0]:.3f}",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(OUT / "calibration_measles.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  ✓ Saved {OUT / 'calibration_measles.png'}")
