"""Orchestration: run the seir stage end-to-end."""


import numpy as np
import pandas as pd

from epimodel.params import DISEASES, POP_2024
from epimodel.paths import DATA, OUT
from epimodel.plotting.seir import (
    plot_calibration,
    plot_intervention_comparison,
    plot_national_vs_frontline,
    plot_R_eff_timeline,
    plot_seir_dynamics,
    plot_sensitivity,
)
from epimodel.seir import (
    calibrate_measles,
    compute_effective_params,
    run_intervention_scenario,
    run_simulation,
    save_parameter_table,
)


def main():
    print("=" * 60)
    print("SEIR Epidemic Modeling — Ukraine War Infrastructure Impact")
    print("=" * 60)

    years_full = list(range(2014, 2027))
    years_war = list(range(2022, 2027))

    # --- 1. Parameter table ---
    print("\n[1/8] Generating parameter summary table...")
    param_df = save_parameter_table()
    print(param_df.to_string(index=False))

    # --- 2. R_eff timeline for all diseases ---
    print("\n[2/8] R_eff timeline (all diseases)...")
    plot_R_eff_timeline()

    # --- 3. Full SEIR dynamics for each disease ---
    print("\n[3/8] SEIR dynamics (full period)...")
    for dk in DISEASES:
        print(f"  Running {DISEASES[dk]['name']}...")
        df = run_simulation(dk, years_full, POP_2024,
                            initial_infected=10)
        plot_seir_dynamics(df, dk)
        # Save simulation data
        df.to_csv(DATA / f"seir_simulation_{dk}.csv", index=False)
        print(f"  ✓ Saved {DATA / f'seir_simulation_{dk}.csv'}")

    # --- 4. National vs frontline ---
    print("\n[4/8] National vs frontline comparison...")
    for dk in ["hepatitis_a", "measles", "diphtheria", "cholera", "polio"]:
        plot_national_vs_frontline(dk)

    # --- 5. Intervention scenarios ---
    print("\n[5/8] Intervention scenario comparison...")
    for dk in DISEASES:
        print(f"  Running {DISEASES[dk]['name']}...")
        df_int = run_intervention_scenario(dk, years_war, POP_2024)
        plot_intervention_comparison(df_int, dk)
        df_int.to_csv(DATA / f"intervention_{dk}.csv", index=False)

    # --- 6. Sensitivity analysis ---
    print("\n[6/8] Sensitivity analysis...")

    # Vaccination coverage
    for dk in ["measles", "pertussis", "diphtheria", "polio"]:
        plot_sensitivity(dk, "vaccination_coverage",
                         "Vaccination Coverage (%)",
                         np.arange(20, 100, 5))

    # Healthcare disruption
    for dk in DISEASES:
        plot_sensitivity(dk, "healthcare_disruption",
                         "Healthcare Disruption (fraction)",
                         np.arange(0, 0.35, 0.025))

    # WASH deficit (hepatitis A + cholera)
    for dk in ["hepatitis_a", "cholera"]:
        plot_sensitivity(dk, "wash_deficit",
                         "WASH Deficit (fraction)",
                         np.arange(0, 0.8, 0.05))

    # Displacement
    for dk in DISEASES:
        plot_sensitivity(dk, "displacement_fraction",
                         "Displacement Fraction",
                         np.arange(0, 0.3, 0.02))

    # --- 7. Summary statistics ---
    print("\n[7/8] Summary statistics...")
    summary = []
    for dk in DISEASES:
        d = DISEASES[dk]
        for period, yrs in [("P1: Pre-war", range(2014, 2020)),
                            ("P2: COVID", range(2020, 2022)),
                            ("P3: Invasion", [2022]),
                            ("P4: War", range(2023, 2027))]:
            r_effs = [compute_effective_params(dk, y)["R_eff"] for y in yrs]
            summary.append({
                "Disease": d["name"],
                "Period": period,
                "R_eff_mean": round(np.mean(r_effs), 2),
                "R_eff_max": round(np.max(r_effs), 2),
            })
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(DATA / "period_summary.csv", index=False)
    print(summary_df.to_string(index=False))

    # --- 8. Calibration against observed data ---
    print("\n[8/8] Calibration against observed measles data...")
    cal_df, cal_rf = calibrate_measles()
    plot_calibration(cal_df)
    print(cal_df.to_string(index=False))

    print("\n" + "=" * 60)
    print(f"DONE. {len(list(OUT.glob('*.png')))} plots saved to {OUT}/")
    print(f"      {len(list(DATA.glob('*.csv')))} CSVs saved to {DATA}/")
    print("=" * 60)
