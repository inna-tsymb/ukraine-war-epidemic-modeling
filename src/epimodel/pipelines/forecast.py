"""Orchestration: run the forecast stage end-to-end."""

from epimodel.ml.forecast import compute_combined_risk, generate_forecast_summary
from epimodel.params import DISEASES
from epimodel.paths import DATA, OUT
from epimodel.plotting.forecast import (
    plot_combined_risk,
    plot_concurrent_epidemics,
    plot_ensemble_uncertainty,
    plot_forecast_all_diseases,
    plot_forecast_single,
    plot_pairwise_risk,
)


def main():
    print("=" * 60)
    print("Scenario-Based Epidemic Forecasting — Ukraine 2027–2035")
    print("=" * 60)

    # --- 1. Individual disease forecasts (3 scenarios each) ---
    print("\n[1/6] Individual disease forecasts...")
    for dk in DISEASES:
        print(f"  {DISEASES[dk]['name_uk']}...")
        plot_forecast_single(dk)

    # --- 2. All diseases comparison ---
    print("\n[2/6] All-disease multi-panel forecast...")
    plot_forecast_all_diseases()

    # --- 3. Ensemble with uncertainty ---
    print("\n[3/6] Ensemble forecasts with prediction intervals...")
    for dk in DISEASES:
        print(f"  {DISEASES[dk]['name_uk']}...")
        plot_ensemble_uncertainty(dk)

    # --- 4. Combined epidemic risk ---
    print("\n[4/6] Combined epidemic risk analysis...")
    risk_df = compute_combined_risk()
    risk_df.to_csv(DATA / "combined_risk.csv", index=False)
    plot_combined_risk(risk_df)

    # --- 5. Concurrent + pairwise risk ---
    print("\n[5/6] Concurrent and pairwise epidemic risk...")
    plot_concurrent_epidemics()
    plot_pairwise_risk()

    # --- 6. Summary table ---
    print("\n[6/6] Forecast summary table...")
    summary = generate_forecast_summary()
    print(
        summary[
            [
                "Disease_uk",
                "Scenario",
                "Total_reported_2027_2035",
                "Peak_year",
                "Est_deaths_disrupted",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 60)
    print(f"DONE. {len(list(OUT.glob('forecast_*.png')))} forecast plots saved")
    print(f"      {len(list(OUT.glob('ensemble_*.png')))} ensemble plots saved")
    print("      + combined risk heatmap + pairwise risk")
    print("=" * 60)
