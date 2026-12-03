"""Plotting functions for ml_advanced."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from epimodel.ml.advanced import POOLED_FEATURES, build_scenario_features_pooled
from epimodel.params import DISEASES
from epimodel.paths import DATA, OUT
from epimodel.scenarios import FORECAST_YEARS, SCENARIOS

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


FEATURE_LABELS_UK = {
    "displacement": "Переміщення\nнаселення",
    "wash_deficit": "Дефіцит\nWASH",
    "healthcare_disruption": "Руйнування\nохорони здоров'я",
    "vaccination_coverage": "Охоплення\nвакцинацією",
    "R_eff": "Ефективне\nR₀",
    "year": "Рік\n(тренд)",
    "war_period": "Період\nвійни",
}


FEATURE_LABELS_UK_SHORT = {
    "displacement": "Переміщення населення",
    "wash_deficit": "Дефіцит WASH",
    "healthcare_disruption": "Руйнування ОЗ",
    "vaccination_coverage": "Охоплення вакцинацією",
    "R_eff": "Ефективне R₀",
    "year": "Рік (тренд)",
    "war_period": "Період війни",
}


POOLED_FEATURE_LABELS = {
    "disease_code": "Хвороба",
    "displacement": "Переміщення населення",
    "wash_deficit": "Дефіцит WASH",
    "healthcare_disruption": "Руйнування ОЗ",
    "vaccination_coverage": "Охоплення вакцинацією",
    "R_eff": "Ефективне R₀",
    "year": "Рік (тренд)",
    "war_period": "Період війни",
}


def plot_shap_analysis(model, train_df):
    """SHAP summary plot — direction + magnitude of feature impact."""
    if not HAS_SHAP:
        print("  ⚠ Skipping SHAP (not installed; pip install 'epimodel[shap]')")
        return

    X = train_df[POOLED_FEATURES]
    X_display = X.copy()
    X_display.columns = [POOLED_FEATURE_LABELS.get(c, c) for c in POOLED_FEATURES]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Summary plot (beeswarm)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_display, show=False, plot_size=None)
    plt.title(
        "SHAP: вплив факторів на log(захворюваність)\n(Gradient Boosting, pooled model, n=78)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'shap_summary.png'}")

    # Bar plot (mean |SHAP|)
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.summary_plot(shap_values, X_display, plot_type="bar", show=False, plot_size=None)
    plt.title(
        "SHAP: середня абсолютна важливість факторів\n(Gradient Boosting, pooled model)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(OUT / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'shap_importance_bar.png'}")

    # Per-disease SHAP (grouped)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    for i, dk in enumerate(DISEASES):
        ax = axes[i]
        mask = train_df["disease"].values == dk
        if mask.sum() == 0:
            continue
        shap_d = shap_values[mask]
        X_d = X_display[mask]

        # Remove disease_code feature for per-disease plot
        dc_idx = list(X_display.columns).index("Хвороба")
        feat_idx = [j for j in range(len(POOLED_FEATURES)) if j != dc_idx]
        shap_d_filtered = shap_d[:, feat_idx]
        X_d_filtered = X_d.iloc[:, feat_idx]

        plt.sca(ax)
        shap.summary_plot(
            shap_d_filtered,
            X_d_filtered,
            plot_type="bar",
            show=False,
            plot_size=None,
            max_display=7,
        )
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)
        ax.tick_params(labelsize=8)

    for j in range(len(DISEASES), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("SHAP: важливість факторів за хворобою", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT / "shap_per_disease.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'shap_per_disease.png'}")

    # Save SHAP values
    shap_df = pd.DataFrame(
        shap_values, columns=[POOLED_FEATURE_LABELS.get(c, c) for c in POOLED_FEATURES]
    )
    shap_df["disease"] = train_df["disease"].values
    shap_df["year"] = train_df["year"].values
    shap_df.to_csv(DATA / "shap_values.csv", index=False)
    print(f"  ✓ {DATA / 'shap_values.csv'}")


def plot_partial_dependence(model, train_df):
    """PDP: how each infrastructure factor affects incidence."""
    X = train_df[POOLED_FEATURES]

    infra_features = [
        "displacement",
        "wash_deficit",
        "healthcare_disruption",
        "vaccination_coverage",
    ]
    infra_indices = [POOLED_FEATURES.index(f) for f in infra_features]
    infra_labels = [POOLED_FEATURE_LABELS[f] for f in infra_features]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    for i, (feat_idx, feat_name, label) in enumerate(
        zip(infra_indices, infra_features, infra_labels)
    ):
        ax = axes[i]
        # Manual PDP
        x_range = np.linspace(X.iloc[:, feat_idx].min(), X.iloc[:, feat_idx].max(), 50)
        pdp_values = []
        for val in x_range:
            X_copy = X.copy()
            X_copy.iloc[:, feat_idx] = val
            preds = model.predict(X_copy.values)
            pdp_values.append(np.expm1(preds).mean())

        ax.plot(x_range, pdp_values, color="#1976D2", linewidth=2)
        ax.fill_between(x_range, pdp_values, alpha=0.1, color="#1976D2")
        ax.set_xlabel(label, fontsize=10)
        if i == 0:
            ax.set_ylabel("Середня прогнозована\nзахворюваність", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

        # Mark current war-level
        if feat_name == "displacement":
            ax.axvline(x=0.094, color="red", linestyle="--", alpha=0.5)
            ax.text(0.096, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")
        elif feat_name == "wash_deficit":
            ax.axvline(x=0.06, color="red", linestyle="--", alpha=0.5)
            ax.text(0.062, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")
        elif feat_name == "healthcare_disruption":
            ax.axvline(x=0.08, color="red", linestyle="--", alpha=0.5)
            ax.text(0.082, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")
        elif feat_name == "vaccination_coverage":
            ax.axvline(x=0.85, color="red", linestyle="--", alpha=0.5)
            ax.text(0.86, ax.get_ylim()[1] * 0.9, "2026", fontsize=8, color="red")

    plt.suptitle(
        "Partial Dependence: вплив факторів руйнування інфраструктури на захворюваність\n"
        "(Gradient Boosting, pooled model | червона лінія = рівень 2026 р.)",
        fontsize=12,
        y=1.05,
    )
    plt.tight_layout()
    plt.savefig(OUT / "partial_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'partial_dependence.png'}")

    # 2D PDP: displacement × WASH interaction
    fig, ax = plt.subplots(figsize=(8, 6))
    disp_range = np.linspace(0.02, 0.20, 30)
    wash_range = np.linspace(0.02, 0.30, 30)
    disp_grid, wash_grid = np.meshgrid(disp_range, wash_range)

    disp_idx = POOLED_FEATURES.index("displacement")
    wash_idx = POOLED_FEATURES.index("wash_deficit")

    pdp_2d = np.zeros_like(disp_grid)
    for i in range(len(disp_range)):
        for j in range(len(wash_range)):
            X_copy = X.copy()
            X_copy.iloc[:, disp_idx] = disp_range[i]
            X_copy.iloc[:, wash_idx] = wash_range[j]
            pdp_2d[j, i] = np.expm1(model.predict(X_copy.values)).mean()

    im = ax.contourf(disp_grid, wash_grid, pdp_2d, levels=20, cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Середня прогнозована захворюваність")
    ax.set_xlabel("Переміщення населення (частка)")
    ax.set_ylabel("Дефіцит WASH (частка)")
    ax.set_title("2D Partial Dependence:\nвзаємодія переміщення × WASH дефіцит")
    ax.plot(0.094, 0.06, "w*", markersize=15, markeredgecolor="black", label="2026")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "partial_dependence_2d.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'partial_dependence_2d.png'}")


def plot_tornado(model, train_df):
    """Tornado: sensitivity of predicted incidence to ±1 SD change in each factor."""
    X = train_df[POOLED_FEATURES]
    baseline_pred = np.expm1(model.predict(X.values)).mean()

    factors = ["displacement", "wash_deficit", "healthcare_disruption", "vaccination_coverage"]
    labels = [POOLED_FEATURE_LABELS[f] for f in factors]

    deltas_up = []
    deltas_down = []

    for f in factors:
        idx = POOLED_FEATURES.index(f)
        sd = X.iloc[:, idx].std()

        # +1 SD
        X_up = X.copy()
        X_up.iloc[:, idx] = X_up.iloc[:, idx] + sd
        pred_up = np.expm1(model.predict(X_up.values)).mean()

        # -1 SD
        X_down = X.copy()
        X_down.iloc[:, idx] = X_down.iloc[:, idx] - sd
        pred_down = np.expm1(model.predict(X_down.values)).mean()

        pct_up = 100 * (pred_up - baseline_pred) / baseline_pred
        pct_down = 100 * (pred_down - baseline_pred) / baseline_pred

        deltas_up.append(pct_up)
        deltas_down.append(pct_down)

    pd.DataFrame(
        {"factor": factors, "pct_change_plus_1sd": deltas_up, "pct_change_minus_1sd": deltas_down}
    ).to_csv(DATA / "tornado_sensitivity.csv", index=False)

    # Sort by absolute range
    ranges = [abs(u - d) for u, d in zip(deltas_up, deltas_down)]
    sort_idx = np.argsort(ranges)

    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = range(len(factors))

    for i, si in enumerate(sort_idx):
        color_up = "#E53935" if deltas_up[si] > 0 else "#43A047"
        color_down = "#43A047" if deltas_down[si] < 0 else "#E53935"
        ax.barh(i, deltas_up[si], height=0.4, color=color_up, alpha=0.8)
        ax.barh(i, deltas_down[si], height=0.4, color=color_down, alpha=0.8)

        # Annotate
        if abs(deltas_up[si]) > 1:
            ax.text(
                deltas_up[si] + (1 if deltas_up[si] > 0 else -1),
                i,
                f"{deltas_up[si]:+.0f}%",
                va="center",
                fontsize=9,
            )
        if abs(deltas_down[si]) > 1:
            ax.text(
                deltas_down[si] + (-1 if deltas_down[si] < 0 else 1),
                i,
                f"{deltas_down[si]:+.0f}%",
                va="center",
                fontsize=9,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels[si] for si in sort_idx], fontsize=10)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Зміна середньої захворюваності (%)")
    ax.set_title(
        "Tornado діаграма: чутливість захворюваності\n"
        "до зміни кожного фактору на ±1 SD\n"
        "(червоний = зростання ризику, зелений = зниження)"
    )
    plt.tight_layout()
    plt.savefig(OUT / "tornado_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'tornado_sensitivity.png'}")


def plot_gb_vs_ridge(gb_model, ridge_preds, train_df):
    """Compare GB and Ridge forecasts for baseline scenario."""
    diseases = list(DISEASES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, dk in enumerate(diseases):
        ax = axes[i]
        # Historical
        hist = train_df[train_df["disease"] == dk]
        ax.plot(
            hist["year"],
            np.expm1(hist["log_cases"]),
            "k-o",
            linewidth=1.5,
            markersize=3,
            label="SEIR (іст.)" if i == 0 else None,
        )

        # GB forecast (baseline)
        feat_bl = build_scenario_features_pooled(dk, "baseline")
        X_bl = feat_bl[POOLED_FEATURES].values
        gb_preds = np.maximum(np.expm1(gb_model.predict(X_bl)), 0)
        ax.plot(
            FORECAST_YEARS,
            gb_preds,
            color="#1976D2",
            linewidth=2,
            linestyle="--",
            label="Gradient Boosting" if i == 0 else None,
        )

        # Ridge forecast (baseline)
        ridge_bl = ridge_preds[
            (ridge_preds["disease"] == dk) & (ridge_preds["scenario_key"] == "baseline")
        ]
        ax.plot(
            ridge_bl["year"],
            ridge_bl["ridge_predicted"],
            color="#FF9800",
            linewidth=2,
            linestyle="-.",
            label="Ridge (poly2)" if i == 0 else None,
        )

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(DISEASES[dk]["name_uk"], fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    for j in range(len(diseases), len(axes)):
        axes[j].set_visible(False)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=10)
    plt.suptitle(
        "Порівняння ML-моделей: Gradient Boosting vs Ridge Regression\n"
        "(базовий сценарій, 2027–2035)",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(OUT / "gb_vs_ridge_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'gb_vs_ridge_comparison.png'}")


def plot_summary_dashboard(gb_model, train_df):
    """Single comprehensive figure for the paper."""
    fig = plt.figure(figsize=(20, 16))

    # Layout: 3 rows × 3 cols
    # Row 1: SEIR R_eff timeline | SHAP bar | Tornado
    # Row 2: PDP (4 factors across)
    # Row 3: Forecast comparison (3 scenarios) for key diseases

    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.3)

    # --- Panel A: Aggregated feature importance (built-in) ---
    ax_a = fig.add_subplot(gs[0, 0:2])
    importances = gb_model.feature_importances_
    labels = [POOLED_FEATURE_LABELS.get(f, f) for f in POOLED_FEATURES]
    idx = np.argsort(importances)
    ax_a.barh(range(len(idx)), importances[idx], color="#1976D2")
    ax_a.set_yticks(range(len(idx)))
    ax_a.set_yticklabels([labels[j] for j in idx], fontsize=9)
    ax_a.set_xlabel("Важливість ознаки", fontsize=9)
    ax_a.set_title("A) Важливість факторів (Gradient Boosting)", fontsize=11)

    # --- Panel B: Tornado ---
    ax_b = fig.add_subplot(gs[0, 2:4])
    X = train_df[POOLED_FEATURES]
    baseline_pred = np.expm1(gb_model.predict(X.values)).mean()
    factors = ["displacement", "wash_deficit", "healthcare_disruption", "vaccination_coverage"]
    t_labels = [POOLED_FEATURE_LABELS[f] for f in factors]
    t_up, t_down = [], []
    for f in factors:
        fi = POOLED_FEATURES.index(f)
        sd = X.iloc[:, fi].std()
        X_u = X.copy()
        X_u.iloc[:, fi] += sd
        X_d = X.copy()
        X_d.iloc[:, fi] -= sd
        t_up.append(
            100 * (np.expm1(gb_model.predict(X_u.values)).mean() - baseline_pred) / baseline_pred
        )
        t_down.append(
            100 * (np.expm1(gb_model.predict(X_d.values)).mean() - baseline_pred) / baseline_pred
        )

    ranges = [abs(u - d) for u, d in zip(t_up, t_down)]
    si = np.argsort(ranges)
    for k, s in enumerate(si):
        ax_b.barh(k, t_up[s], height=0.4, color="#E53935" if t_up[s] > 0 else "#43A047", alpha=0.8)
        ax_b.barh(
            k, t_down[s], height=0.4, color="#43A047" if t_down[s] < 0 else "#E53935", alpha=0.8
        )
    ax_b.set_yticks(range(len(factors)))
    ax_b.set_yticklabels([t_labels[s] for s in si], fontsize=9)
    ax_b.axvline(x=0, color="black", linewidth=0.5)
    ax_b.set_xlabel("Зміна захворюваності (%)", fontsize=9)
    ax_b.set_title("B) Tornado: чутливість до ±1 SD", fontsize=11)

    # --- Row 2: PDP for 4 factors ---
    for col, f in enumerate(factors):
        ax = fig.add_subplot(gs[1, col])
        fi = POOLED_FEATURES.index(f)
        x_range = np.linspace(X.iloc[:, fi].min(), X.iloc[:, fi].max(), 40)
        pdp_vals = []
        for val in x_range:
            X_c = X.copy()
            X_c.iloc[:, fi] = val
            pdp_vals.append(np.expm1(gb_model.predict(X_c.values)).mean())
        ax.plot(x_range, pdp_vals, color="#1976D2", linewidth=2)
        ax.fill_between(x_range, pdp_vals, alpha=0.1, color="#1976D2")
        ax.set_xlabel(POOLED_FEATURE_LABELS[f], fontsize=9)
        if col == 0:
            ax.set_ylabel("Прогноз. захв.", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)
        panel_letter = chr(ord("C") + col)
        ax.set_title(f"{panel_letter}) PDP: {FEATURE_LABELS_UK_SHORT[f]}", fontsize=10)

    # --- Row 3: Forecast for 4 key diseases ---
    key_diseases = ["measles", "pertussis", "diphtheria", "hepatitis_a"]
    for col, dk in enumerate(key_diseases):
        ax = fig.add_subplot(gs[2, col])
        hist = train_df[train_df["disease"] == dk]
        ax.plot(hist["year"], np.expm1(hist["log_cases"]), "k-o", linewidth=1.2, markersize=3)

        for sc_key, sc in SCENARIOS.items():
            feat = build_scenario_features_pooled(dk, sc_key)
            preds = np.maximum(np.expm1(gb_model.predict(feat[POOLED_FEATURES].values)), 0)
            ax.plot(
                FORECAST_YEARS,
                preds,
                color=sc["color"],
                linewidth=1.5,
                linestyle="--",
                label=sc["name_uk"] if col == 0 else None,
            )

        ax.axvline(x=2026.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{chr(ord('G') + col)}) {DISEASES[dk]['name_uk']}", fontsize=10)
        ax.yaxis.set_major_formatter(mticker.EngFormatter())
        ax.tick_params(labelsize=8)

    fig.legend(
        *fig.axes[-1].get_legend_handles_labels()
        if any(fig.axes[-1].get_legend_handles_labels()[1])
        else fig.axes[-4].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.02),
    )

    plt.suptitle(
        "ML-аналіз впливу руйнування інфраструктури на епідемічний ризик в Україні",
        fontsize=14,
        y=1.01,
        fontweight="bold",
    )
    plt.savefig(OUT / "ml_summary_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {OUT / 'ml_summary_dashboard.png'}")
