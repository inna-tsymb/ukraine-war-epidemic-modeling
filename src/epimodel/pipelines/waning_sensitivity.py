"""Orchestration: run the waning-immunity sensitivity analysis."""

from epimodel.ml.waning import forecast_table, history_table, ml_table
from epimodel.params import WANING_SENSITIVITY_YEARS
from epimodel.paths import DATA
from epimodel.plotting.waning import plot_waning_sensitivity


def main():
    print("=" * 60)
    print("Sensitivity to waning immunity:", WANING_SENSITIVITY_YEARS)
    print("=" * 60)

    print("\n[1/4] Forecasts 2027-2035 (main vs sensitivity)...")
    forecast = forecast_table()
    forecast.to_csv(DATA / "waning_sensitivity_forecast.csv", index=False)
    print(forecast.to_string(index=False))

    print("\n[2/4] Historical simulation 2014-2026...")
    history = history_table()
    history.to_csv(DATA / "waning_sensitivity_history.csv", index=False)

    print("\n[3/4] Gradient Boosting fit (leave-one-out)...")
    ml = ml_table()
    ml.to_csv(DATA / "waning_sensitivity_ml.csv", index=False)
    print(ml.to_string(index=False))

    print("\n[4/4] Figure...")
    plot_waning_sensitivity(history, forecast)
