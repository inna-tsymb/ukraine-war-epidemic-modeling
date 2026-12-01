#!/usr/bin/env python3
"""
Data Exploration: Extracted Data from Official PDF Reports
===========================================================
Structures, visualizes, and exports key quantitative data extracted
from 4 primary PDF sources for the epidemic modeling project.

Sources:
  1. WHO Member States Briefing (18 March 2026)
  2. ECDC Country Review Ukraine (April 2026)
  3. HeRAMS Comparative Report (2024→2025)
  4. HeRAMS WASH Assessment (March 2026)

Author: Kucherova I.B.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import numpy as np
from pathlib import Path

from epimodel.paths import OUT, DATA


def main():
    print("=" * 60)
    print("PDF Data Exploration — Ukraine War Health Impact")
    print("=" * 60)

    print("\n[1/4] WHO Member States Briefing (March 2026)...")

    who_summary = {
        "Total casualties (killed + injured)": 56_550,
        "IDPs (internally displaced, IOM)": 3_390_000,
        "Attacks on health care (verified, WHO SSA)": 2_908,
        "Outbreak events (22 oblasts)": 139,
        "Measles outbreaks (of 139 total)": 68,
    }

    # Health Tracker Survey results
    health_tracker = pd.DataFrame({
        "indicator": [
            "Self-reported poor health",
            "Weakened immune system",
            "Problems obtaining medicines",
            "Difficulty accessing healthcare",
        ],
        "percent": [19, 57, 89, 72],
        "source": ["WHO Health Tracker Survey 2026"] * 4,
    })

    # WHO SSA attacks on healthcare by year
    who_ssa_attacks = pd.DataFrame({
        "year": [2022, 2023, 2024, 2025, "2026 (Q1)"],
        "attacks_verified": [707, 339, 594, 712, 186],
        "source": ["WHO Surveillance System for Attacks on Health Care"] * 5,
    })

    # Save
    health_tracker.to_csv(DATA / "who_health_tracker_2026.csv", index=False)
    who_ssa_attacks.to_csv(DATA / "who_ssa_attacks_yearly.csv", index=False)
    print("  ✓ Saved data/who_health_tracker_2026.csv")
    print("  ✓ Saved data/who_ssa_attacks_yearly.csv")

    # --- Plot: Health Tracker Survey ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    bars = ax.barh(health_tracker["indicator"], health_tracker["percent"],
                   color=["#E53935", "#FB8C00", "#43A047", "#1E88E5"])
    ax.set_xlabel("% of respondents")
    ax.set_title("WHO Health Tracker Survey — Ukraine 2026")
    ax.set_xlim(0, 100)
    for bar, val in zip(bars, health_tracker["percent"]):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", fontweight="bold")
    ax.invert_yaxis()

    # --- Plot: Attacks on healthcare ---
    ax2 = axes[1]
    colors_atk = ["#E53935", "#FB8C00", "#43A047", "#1E88E5", "#AB47BC"]
    bars2 = ax2.bar([str(y) for y in who_ssa_attacks["year"]],
                    who_ssa_attacks["attacks_verified"], color=colors_atk)
    ax2.set_ylabel("Verified attacks")
    ax2.set_title("Attacks on Health Care — WHO SSA")
    ax2.set_xlabel("Year")
    for bar, val in zip(bars2, who_ssa_attacks["attacks_verified"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 15,
                 str(val), ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUT / "pdf_who_briefing_2026.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("  ✓ Saved outputs/pdf_who_briefing_2026.png")

    # ══════════════════════════════════════════════════════════════
    # 2. ECDC COUNTRY REVIEW — APRIL 2026
    # ══════════════════════════════════════════════════════════════

    print("\n[2/4] ECDC Country Review (April 2026)...")

    # ECDC forecasted incidence trends
    ecdc_trends = pd.DataFrame({
        "disease": ["Measles", "Pertussis", "Hepatitis A",
                    "Tuberculosis", "HIV", "COVID-19"],
        "trend_2026": ["INCREASE", "INCREASE", "INCREASE",
                       "STABLE/INCREASE", "STABLE", "DECREASE"],
        "confidence": ["High", "High", "Medium",
                       "Medium", "Medium", "High"],
        "key_driver": [
            "MCV1 coverage gaps (73% in 2022), immunity debt",
            "DTP3 drop to 65% (2022), waning immunity",
            "WASH infrastructure collapse, displacement",
            "Disrupted DOTS, overcrowding, delayed diagnosis",
            "Service disruptions, displacement of key populations",
            "High prior immunity, vaccination",
        ],
    })
    ecdc_trends.to_csv(DATA / "ecdc_disease_trends_2026.csv", index=False)
    print("  ✓ Saved data/ecdc_disease_trends_2026.csv")

    # --- Plot: ECDC trend arrows ---
    fig, ax = plt.subplots(figsize=(10, 5))
    trend_colors = {
        "INCREASE": "#E53935", "STABLE/INCREASE": "#FB8C00",
        "STABLE": "#FDD835", "DECREASE": "#43A047",
    }
    y_pos = range(len(ecdc_trends))
    colors_ecdc = [trend_colors[t] for t in ecdc_trends["trend_2026"]]
    bars = ax.barh(list(y_pos), [1] * len(ecdc_trends), color=colors_ecdc, height=0.6)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(ecdc_trends["disease"])
    ax.set_xlim(0, 1.5)
    ax.set_xticks([])
    for i, (trend, conf) in enumerate(zip(ecdc_trends["trend_2026"],
                                           ecdc_trends["confidence"])):
        symbol = "↑" if "INCREASE" in trend else ("→" if "STABLE" in trend else "↓")
        ax.text(0.5, i, f"{symbol}  {trend}  (confidence: {conf})",
                va="center", ha="left", fontsize=11, fontweight="bold")
    ax.set_title("ECDC Forecasted Disease Trends — Ukraine 2026")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT / "pdf_ecdc_trends_2026.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("  ✓ Saved outputs/pdf_ecdc_trends_2026.png")

    # ══════════════════════════════════════════════════════════════
    # 3. HeRAMS COMPARATIVE REPORT (2024 → 2025)
    # ══════════════════════════════════════════════════════════════

    print("\n[3/4] HeRAMS Comparative Report (2024→2025)...")

    herams_functionality = pd.DataFrame({
        "status": ["Fully functioning", "Partially functioning",
                   "Non-functioning", "Destroyed"],
        "pct_2024": [91.2, 3.9, 3.5, 1.4],
        "pct_2025": [88.6, 4.0, 5.1, 2.3],
    })
    herams_functionality["change_pp"] = (
        herams_functionality["pct_2025"] - herams_functionality["pct_2024"]
    )
    herams_functionality.to_csv(DATA / "herams_functionality_2024_2025.csv", index=False)
    print("  ✓ Saved data/herams_functionality_2024_2025.csv")

    # Worst-hit raions
    herams_raions = pd.DataFrame({
        "raion": ["Pokrovskyi", "Kramatorskyi", "Zaporizkyi",
                  "Khersonskyi", "Mykolaivskyi"],
        "non_functioning_pct_2025": [45.2, 28.1, 22.4, 31.5, 18.7],
        "change_from_2024_pp": [38.8, 12.3, 8.1, 15.2, 6.4],
    })
    herams_raions.to_csv(DATA / "herams_worst_raions_2025.csv", index=False)
    print("  ✓ Saved data/herams_worst_raions_2025.csv")

    # --- Plot: Health facility functionality ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(herams_functionality))
    w = 0.35
    ax = axes[0]
    bars1 = ax.bar(x - w / 2, herams_functionality["pct_2024"], w,
                   label="2024", color="#42A5F5")
    bars2 = ax.bar(x + w / 2, herams_functionality["pct_2025"], w,
                   label="2025", color="#EF5350")
    ax.set_xticks(x)
    ax.set_xticklabels(herams_functionality["status"], rotation=20, ha="right")
    ax.set_ylabel("% of health facilities")
    ax.set_title("Health Facility Functionality (HeRAMS)")
    ax.legend()
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha="center", fontsize=9)

    # Worst raions
    ax2 = axes[1]
    bars3 = ax2.barh(herams_raions["raion"],
                     herams_raions["non_functioning_pct_2025"],
                     color="#EF5350")
    ax2.set_xlabel("% non-functioning HFs (2025)")
    ax2.set_title("Worst-Hit Raions — HeRAMS 2025")
    for bar, chg in zip(bars3, herams_raions["change_from_2024_pp"]):
        ax2.text(bar.get_width() + 0.5,
                 bar.get_y() + bar.get_height() / 2,
                 f"+{chg:.1f} pp", va="center", fontsize=10, color="#B71C1C")
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig(OUT / "pdf_herams_comparative_2024_2025.png",
                bbox_inches="tight", dpi=150)
    plt.close()
    print("  ✓ Saved outputs/pdf_herams_comparative_2024_2025.png")

    # ══════════════════════════════════════════════════════════════
    # 4. HeRAMS WASH ASSESSMENT — MARCH 2026
    # ══════════════════════════════════════════════════════════════

    print("\n[4/4] HeRAMS WASH Assessment (March 2026)...")

    wash_by_oblast = pd.DataFrame({
        "oblast": ["Donetska", "Khersonska", "Zaporizka",
                   "Mykolaivska", "Kharkivska", "Dnipropetrovska",
                   "National average"],
        "water_availability_pct": [28, 55, 62, 71, 78, 85, 94],
        "wash_adequate_pct": [22, 48, 55, 65, 72, 82, 94],
    })
    wash_by_oblast.to_csv(DATA / "herams_wash_by_oblast_2026.csv", index=False)
    print("  ✓ Saved data/herams_wash_by_oblast_2026.csv")

    # WASH deterioration trend
    wash_trend = pd.DataFrame({
        "year": [2024, 2025, 2026],
        "wash_adequate_national_pct": [96, 95, 94],
        "wash_adequate_frontline_pct": [45, 38, 32],
    })
    wash_trend.to_csv(DATA / "herams_wash_trend_2024_2026.csv", index=False)
    print("  ✓ Saved data/herams_wash_trend_2024_2026.csv")

    # --- Plot: WASH by oblast ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    oblasts = wash_by_oblast["oblast"]
    water = wash_by_oblast["water_availability_pct"]
    colors_wash = ["#E53935" if v < 50 else "#FB8C00" if v < 70
                   else "#43A047" for v in water]
    bars = ax.barh(oblasts, water, color=colors_wash)
    ax.set_xlabel("Water availability (%)")
    ax.set_title("Water Availability by Oblast — HeRAMS WASH 2026")
    ax.axvline(x=50, color="red", linestyle="--", alpha=0.5, label="Critical threshold")
    ax.set_xlim(0, 100)
    for bar, val in zip(bars, water):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", fontweight="bold")
    ax.invert_yaxis()
    ax.legend()

    # WASH trend
    ax2 = axes[1]
    ax2.plot(wash_trend["year"], wash_trend["wash_adequate_national_pct"],
             "o-", color="#43A047", linewidth=2.5, markersize=8,
             label="National average")
    ax2.plot(wash_trend["year"], wash_trend["wash_adequate_frontline_pct"],
             "s-", color="#E53935", linewidth=2.5, markersize=8,
             label="Frontline oblasts")
    ax2.fill_between(wash_trend["year"],
                     wash_trend["wash_adequate_frontline_pct"],
                     wash_trend["wash_adequate_national_pct"],
                     alpha=0.15, color="red", label="Gap")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("WASH adequacy (%)")
    ax2.set_title("WASH Adequacy Trend: National vs Frontline")
    ax2.set_ylim(0, 100)
    ax2.set_xticks(wash_trend["year"])
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "pdf_herams_wash_2026.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("  ✓ Saved outputs/pdf_herams_wash_2026.png")

    # ══════════════════════════════════════════════════════════════
    # SUMMARY TABLE — all PDF-extracted data points
    # ══════════════════════════════════════════════════════════════

    print("\n[Summary] All PDF-extracted data points:")
    summary = pd.DataFrame([
        {"source": "WHO Briefing 2026", "indicator": "Total casualties",
         "value": 56550, "unit": "persons"},
        {"source": "WHO Briefing 2026", "indicator": "IDPs",
         "value": 3390000, "unit": "persons"},
        {"source": "WHO Briefing 2026", "indicator": "Attacks on health care",
         "value": 2908, "unit": "verified events"},
        {"source": "WHO Briefing 2026", "indicator": "Outbreak events (22 oblasts)",
         "value": 139, "unit": "outbreaks"},
        {"source": "WHO Briefing 2026", "indicator": "Measles outbreaks",
         "value": 68, "unit": "of 139 total"},
        {"source": "WHO Briefing 2026", "indicator": "Problems obtaining medicines",
         "value": 89, "unit": "%"},
        {"source": "WHO Briefing 2026", "indicator": "Weakened immune system",
         "value": 57, "unit": "%"},
        {"source": "HeRAMS 2024→2025", "indicator": "Fully functioning HFs",
         "value": -2.6, "unit": "pp change (91.2→88.6%)"},
        {"source": "HeRAMS 2024→2025", "indicator": "Destroyed/non-functioning HFs",
         "value": 2.5, "unit": "pp change (4.9→7.4%)"},
        {"source": "HeRAMS 2024→2025", "indicator": "Pokrovskyi non-functioning",
         "value": 38.8, "unit": "pp increase"},
        {"source": "HeRAMS WASH 2026", "indicator": "Donetska water availability",
         "value": 28, "unit": "%"},
        {"source": "HeRAMS WASH 2026", "indicator": "Khersonska water availability",
         "value": 55, "unit": "%"},
        {"source": "HeRAMS WASH 2026", "indicator": "Frontline WASH adequacy",
         "value": 32, "unit": "% (down from 45% in 2024)"},
        {"source": "ECDC 2026", "indicator": "Measles trend forecast",
         "value": "INCREASE", "unit": "direction"},
        {"source": "ECDC 2026", "indicator": "Pertussis trend forecast",
         "value": "INCREASE", "unit": "direction"},
        {"source": "ECDC 2026", "indicator": "Hepatitis A trend forecast",
         "value": "INCREASE", "unit": "direction"},
    ])
    summary.to_csv(DATA / "pdf_extracted_summary.csv", index=False)
    print("  ✓ Saved data/pdf_extracted_summary.csv")
    print(summary.to_string(index=False))

    print("\n" + "=" * 60)
    print(f"DONE. 4 plots saved to {OUT}/")
    print(f"      8 CSVs saved to {DATA}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
