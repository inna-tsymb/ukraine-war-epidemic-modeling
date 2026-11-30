"""Orchestration: run the ml_advanced stage end-to-end."""


from epimodel.ml.advanced import build_pooled_data, train_linear_model, train_pooled_model
from epimodel.paths import DATA, OUT
from epimodel.plotting.ml_advanced import (
    plot_gb_vs_ridge,
    plot_partial_dependence,
    plot_shap_analysis,
    plot_summary_dashboard,
    plot_tornado,
)


def main():
    print("=" * 60)
    print("Advanced ML Analysis — Ukraine Epidemic Modeling")
    print("=" * 60)

    # 1. Build data
    print("\n[1/7] Building pooled training data...")
    train_df = build_pooled_data()
    train_df.to_csv(DATA / "ml_pooled_training.csv", index=False)
    print(f"  ✓ {len(train_df)} samples (6 diseases × 13 years)")

    # 2. Pooled GB
    print("\n[2/7] Training pooled Gradient Boosting (LOO-CV)...")
    gb_model = train_pooled_model(train_df)

    # 3. SHAP
    print("\n[3/7] SHAP analysis...")
    plot_shap_analysis(gb_model, train_df)

    # 4. PDP
    print("\n[4/7] Partial Dependence Plots...")
    plot_partial_dependence(gb_model, train_df)

    # 5. Linear model
    print("\n[5/7] Ridge regression with interactions...")
    ridge_model, poly, scaler, ridge_preds, ridge_r2 = train_linear_model(train_df)
    plot_gb_vs_ridge(gb_model, ridge_preds, train_df)

    # 6. Tornado
    print("\n[6/7] Tornado sensitivity diagram...")
    plot_tornado(gb_model, train_df)

    # 7. Summary dashboard
    print("\n[7/7] Summary dashboard figure...")
    plot_summary_dashboard(gb_model, train_df)

    print("\n" + "=" * 60)
    print("DONE. Advanced ML outputs:")
    print(f"  SHAP:      {OUT / 'shap_summary.png'}")
    print(f"             {OUT / 'shap_importance_bar.png'}")
    print(f"             {OUT / 'shap_per_disease.png'}")
    print(f"  PDP:       {OUT / 'partial_dependence.png'}")
    print(f"             {OUT / 'partial_dependence_2d.png'}")
    print(f"  Tornado:   {OUT / 'tornado_sensitivity.png'}")
    print(f"  GB vs Ridge: {OUT / 'gb_vs_ridge_comparison.png'}")
    print(f"  Dashboard: {OUT / 'ml_summary_dashboard.png'}")
    print("=" * 60)
