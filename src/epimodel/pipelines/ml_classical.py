"""Orchestration: run the ml_classical stage end-to-end."""

from epimodel.ml.classical import (
    build_training_data,
    generate_ml_summary,
    ml_forecast_scenarios,
    seir_baseline_reference,
    train_per_disease_models,
)
from epimodel.params import DISEASES
from epimodel.paths import DATA, OUT
from epimodel.plotting.ml_classical import (
    plot_feature_importance,
    plot_ml_vs_seir,
    plot_seir_vs_ml_comparison,
)
from epimodel.scenarios import HIST_YEARS


def main():
    print("=" * 60)
    print("Classical ML Epidemic Forecasting — Ukraine 2027–2035")
    print("Gradient Boosting + Infrastructure Destruction Features")
    print("=" * 60)

    # --- 1. Build training data ---
    print("\n[1/6] Building training data from SEIR simulations...")
    train_df = build_training_data()
    train_df.to_csv(DATA / "ml_training_data.csv", index=False)
    print(f"  ✓ {len(train_df)} samples ({len(DISEASES)} diseases × {len(HIST_YEARS)} years)")

    # --- 2. Train models ---
    print("\n[2/6] Training Gradient Boosting models (LOO-CV)...")
    models, metrics_df = train_per_disease_models(train_df)
    metrics_df.to_csv(DATA / "ml_model_metrics.csv", index=False)
    print(f"  ✓ {DATA / 'ml_model_metrics.csv'}")

    # --- 3. Feature importance ---
    print("\n[3/6] Feature importance analysis...")
    plot_feature_importance(models)

    # --- 4. Scenario forecasts ---
    print("\n[4/6] ML scenario forecasts 2027-2035...")
    ml_preds = ml_forecast_scenarios(models, train_df)
    ml_preds.to_csv(DATA / "ml_predictions.csv", index=False)
    plot_ml_vs_seir(ml_preds, train_df)

    # --- 5. SEIR vs ML comparison ---
    print("\n[5/6] SEIR vs ML comparison...")
    seir_ref = {dk: seir_baseline_reference(dk) for dk in DISEASES}
    comp_df = plot_seir_vs_ml_comparison(ml_preds, train_df, seir_ref)
    if comp_df is not None:
        print(comp_df.to_string(index=False))

    # --- 6. Summary ---
    print("\n[6/6] ML forecast summary...")
    summary = generate_ml_summary(ml_preds)
    print(
        summary[
            ["Disease_uk", "Scenario", "ML_total_2027_2035", "ML_peak_year", "Est_deaths_disrupted"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("DONE. ML analysis outputs:")
    print(f"  - Feature importance: {OUT / 'ml_feature_importance.png'}")
    print(f"  - Aggregated factors: {OUT / 'ml_feature_importance_aggregated.png'}")
    print(f"  - ML forecasts:      {OUT / 'ml_forecast_all.png'}")
    print(f"  - SEIR vs ML:        {OUT / 'seir_vs_ml_comparison.png'}")
    print(f"  - Training data:     {DATA / 'ml_training_data.csv'}")
    print(f"  - Model metrics:     {DATA / 'ml_model_metrics.csv'}")
    print(f"  - Predictions:       {DATA / 'ml_predictions.csv'}")
    print("=" * 60)
