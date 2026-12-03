"""SEIR Epidemic Modeling: Impact of War-Related Infrastructure Destruction
on Disease Transmission in Ukraine (2014-2026)

Three disease scenarios:
  1. Measles  — vaccine-preventable, airborne, R₀≈12-18
  2. Hepatitis A — waterborne, linked to WASH infrastructure
  3. Pertussis — vaccine-preventable, respiratory, R₀≈5-7

Four periods:
  P1: Pre-war baseline (2014-2019)
  P2: COVID shock (2020-2021)
  P3: Invasion shock (2022)
  P4: War dynamics (2023-2026)

Infrastructure destruction modifies:
  β (transmission) via displacement, overcrowding, WASH collapse
  γ (recovery) via healthcare access disruption
  S (susceptible pool) via vaccination coverage decline

Data sources: WUENIC, HeRAMS, IOM DTM, WHO SSA, World Bank RDNA,
             ECDC, PHC Form №1, WHO Member States Briefing 2026

Author: Kucherova I.B."""

import numpy as np
import pandas as pd
from scipy.integrate import odeint

from epimodel.params import (
    BIRTH_RATE,
    DISEASES,
    DISPLACEMENT,
    ESTIMATED_CASES,
    HEALTHCARE_DISRUPTION,
    INITIAL_IMMUNITY,
    OBSERVED_CASES,
    POP_2024,
    REPORTING_FRACTION,
    VACCINATION,
    WASH_DEFICIT,
    WASH_DEFICIT_FRONTLINE,
)
from epimodel.paths import DATA


def seir_ode(y, t, beta, sigma, gamma, mu, N, omega=0):
    """
    SEIRS with vital dynamics, non-negativity clamping, and waning immunity.
    omega = waning rate (1/duration_of_immunity_in_days); 0 = lifelong.
    """
    S, E, I, R = [max(v, 0) for v in y]
    force = beta * S * I / N
    dSdt = mu * N - force - mu * S + omega * R
    dEdt = force - sigma * E - mu * E
    dIdt = sigma * E - gamma * I - mu * I
    dRdt = gamma * I - mu * R - omega * R
    return [dSdt, dEdt, dIdt, dRdt]


def compute_effective_params(disease_key, year, scenario="national"):
    """
    Compute time-varying β and γ based on war modifiers.

    R_eff = β_eff / γ_eff
    β_eff = β_base * (1 + α_displ * d + α_wash * w + α_crowd * c)
    γ_eff = γ_base * (1 - h)

    where:
      d = displacement fraction
      w = WASH deficit
      h = healthcare disruption fraction
      c = crowding factor (derived from displacement)
    """
    disease = DISEASES[disease_key]
    R0 = disease["R0"]
    sigma = disease["sigma"]
    gamma_base = disease["gamma"]

    # Baseline β from R0: R0 = β / γ → β = R0 * γ
    beta_base = R0 * gamma_base

    # --- Vaccination effect on susceptible pool ---
    vax_key = disease["vaccine_key"]
    if vax_key and vax_key in VACCINATION:
        coverage = VACCINATION[vax_key].get(year, 90) / 100.0
        # Effective susceptible fraction among birth cohort
        # Accumulated immunity gap from years of low coverage
        susceptible_modifier = 1.0 - coverage
    else:
        susceptible_modifier = 1.0  # hepA — no routine vaccination

    # --- Displacement effect on transmission ---
    displ = DISPLACEMENT.get(year, 0.03)
    alpha_displacement = 0.3  # displacement increases contact rate by up to 30%

    # --- WASH effect (primarily for hepatitis A) ---
    if scenario == "frontline":
        wash = WASH_DEFICIT_FRONTLINE.get(year, 0.03)
    else:
        wash = WASH_DEFICIT.get(year, 0.02)

    # WASH effect: high for fecal-oral diseases
    alpha_wash = (
        1.5 if disease_key in ("hepatitis_a", "cholera") else 0.5 if disease_key == "polio" else 0.1
    )

    # --- Crowding in shelters/collective centers ---
    crowding = min(displ * 0.5, 0.15)  # capped
    alpha_crowd = (
        0.4
        if disease_key in ("measles", "pertussis", "diphtheria")
        else 0.25
        if disease_key == "polio"
        else 0.1
    )  # cholera/hepA: 0.1 (WASH-driven)

    # --- Compute effective β ---
    # Baseline WASH factor: for diseases controlled by water infrastructure
    # (cholera), this reduces beta even before war disruption
    infra_baseline = disease.get("baseline_infra_factor", 1.0)
    beta_eff = (
        beta_base
        * infra_baseline
        * (1 + alpha_displacement * displ + alpha_wash * wash + alpha_crowd * crowding)
    )

    # --- Healthcare disruption effect on γ ---
    h = HEALTHCARE_DISRUPTION.get(year, 0.02)
    gamma_eff = gamma_base * (1 - h)
    # Ensure γ doesn't go to zero
    gamma_eff = max(gamma_eff, gamma_base * 0.5)

    # --- R_eff (basic, without S/N adjustment; true R_eff computed in sim) ---
    R_eff_basic = beta_eff / gamma_eff

    return {
        "beta": beta_eff,
        "sigma": sigma,
        "gamma": gamma_eff,
        "R_eff": R_eff_basic,
        "susceptible_modifier": susceptible_modifier,
        "displacement": displ,
        "wash_deficit": wash,
        "healthcare_disruption": h,
    }


def run_simulation(disease_key, years, population, scenario="national", initial_infected=10):
    """
    Run multi-year SEIR simulation with annually varying parameters.

    Returns DataFrame with daily S, E, I, R, cumulative cases.
    """
    disease = DISEASES[disease_key]
    mu = BIRTH_RATE  # simplified: same birth/death

    all_results = []

    # Waning immunity rate (omega): R → S
    waning_years = disease.get("waning_years", None)
    if waning_years:
        omega = 1.0 / (waning_years * 365)  # daily rate
    else:
        omega = 0.0  # lifelong immunity

    # --- Realistic initial immunity based on historical vaccination ---
    # Measles: 95% accounts for high Soviet-era + early independence coverage,
    # placing R_eff just below 1 so outbreak builds as immunity gaps accumulate
    base_immunity = INITIAL_IMMUNITY[disease_key]

    # Annual importation rate: simulates stochastic re-introduction
    # from neighboring countries / endemic reservoirs
    ANNUAL_IMPORTATION = {
        "measles": {
            2014: 2,
            2015: 3,
            2016: 5,
            2017: 500,
            2018: 300,
            2019: 50,
            2020: 2,
            2021: 1,
            2022: 10,
            2023: 20,
            2024: 30,
            2025: 40,
            2026: 50,
        },
        "hepatitis_a": 20,
        "pertussis": 15,
        "diphtheria": 2,
        "cholera": 1,
        "polio": {
            2014: 1,
            2015: 1,
            2016: 1,
            2017: 1,
            2018: 1,
            2019: 1,
            2020: 0,
            2021: 2,  # 2021: actual cVDPV2 outbreak
            2022: 5,
            2023: 3,
            2024: 3,
            2025: 4,
            2026: 4,
        },
    }

    # Catch-up vaccination campaigns (fraction of current S moved to R)
    # Ukraine 2018-2019: ~5M supplementary doses after 2017 outbreak
    CATCH_UP_VACCINATION = {
        "measles": {2019: 0.10},  # 10% end-of-year; campaign was response to outbreak
    }
    annual_imports = ANNUAL_IMPORTATION.get(disease_key, 5)

    I0 = initial_infected
    E0 = I0 * 2
    R0_pop = population * base_immunity
    S0 = population - E0 - I0 - R0_pop

    current_state = [S0, E0, I0, R0_pop]
    cumulative_cases = 0

    for year in years:
        params = compute_effective_params(disease_key, year, scenario)

        S, E, I, R = current_state

        # Clamp to prevent numerical drift
        S = max(S, 0)
        E = max(E, 0)
        I = max(I, 0)
        R = max(R, 0)

        # --- Annual importation seeding ---
        imp = ANNUAL_IMPORTATION.get(disease_key, 1)
        if isinstance(imp, dict):
            annual_imports = imp.get(year, 5)
        else:
            annual_imports = imp
        I = max(I, annual_imports)

        # --- Vaccination adjustment ---
        # NOTE: ODE already adds mu*N births to S continuously.
        # Here we only SUBTRACT vaccinated fraction from S -> R.
        # This avoids double-counting births.
        vax_key = disease["vaccine_key"]
        if vax_key and vax_key in VACCINATION:
            coverage = VACCINATION[vax_key].get(year, 90) / 100.0
            birth_cohort = population * BIRTH_RATE * 365
            vaccinated = birth_cohort * coverage
            S -= vaccinated
            R += vaccinated
            S = max(S, 0)
        # else: no vaccination, ODE births all stay in S (correct)

        N = population

        t = np.linspace(0, 365, 366)
        sol = odeint(
            seir_ode,
            [S, E, I, R],
            t,
            args=(params["beta"], params["sigma"], params["gamma"], mu, N, omega),
            mxstep=10000,
        )

        for day_idx in range(366):
            day_of_sim = (year - years[0]) * 365 + day_idx
            s_i = max(sol[day_idx, 0], 0)
            i_i = max(sol[day_idx, 2], 0)
            new_cases = params["beta"] * s_i * i_i / N
            cumulative_cases += new_cases
            # True R_eff = R0_modified * (S/N)
            true_R_eff = params["R_eff"] * (s_i / N)
            all_results.append(
                {
                    "day": day_of_sim,
                    "year": year,
                    "day_of_year": day_idx,
                    "S": sol[day_idx, 0],
                    "E": sol[day_idx, 1],
                    "I": max(sol[day_idx, 2], 0),
                    "R": sol[day_idx, 3],
                    "new_infections": new_cases,
                    "cumulative_cases": cumulative_cases,
                    "R_eff": true_R_eff,
                    "R0_modified": params["R_eff"],
                    "beta": params["beta"],
                    "gamma": params["gamma"],
                    "scenario": scenario,
                }
            )

        current_state = list(sol[-1])

        # --- Catch-up vaccination (post-outbreak campaigns, end-of-year) ---
        catchup_schedule = CATCH_UP_VACCINATION.get(disease_key, {})
        if isinstance(catchup_schedule, dict) and year in catchup_schedule:
            catchup_frac = catchup_schedule[year]
            S_end, E_end, I_end, R_end = current_state
            catchup_moved = max(S_end, 0) * catchup_frac
            current_state = [S_end - catchup_moved, E_end, I_end, R_end + catchup_moved]

    return pd.DataFrame(all_results)


def sensitivity_analysis(disease_key, param_name, values, base_year=2024, population=POP_2024):
    """
    One-at-a-time sensitivity: vary one parameter, record R_eff
    and peak prevalence.
    """
    results = []
    disease = DISEASES[disease_key]

    for val in values:
        # Override the specific parameter
        params = compute_effective_params(disease_key, base_year)

        if param_name == "vaccination_coverage":
            # Recalculate with modified coverage
            S0 = population * (1 - val / 100)
            R0_pop = population * (val / 100)
        elif param_name == "displacement_fraction":
            old_displ = DISPLACEMENT.get(base_year, 0.1)
            DISPLACEMENT[base_year] = val
            params = compute_effective_params(disease_key, base_year)
            DISPLACEMENT[base_year] = old_displ
        elif param_name == "healthcare_disruption":
            old_h = HEALTHCARE_DISRUPTION.get(base_year, 0.05)
            HEALTHCARE_DISRUPTION[base_year] = val
            params = compute_effective_params(disease_key, base_year)
            HEALTHCARE_DISRUPTION[base_year] = old_h
        elif param_name == "wash_deficit":
            old_w = WASH_DEFICIT.get(base_year, 0.04)
            WASH_DEFICIT[base_year] = val
            params = compute_effective_params(disease_key, base_year)
            WASH_DEFICIT[base_year] = old_w

        INIT_IMM = {
            "measles": 0.945,
            "hepatitis_a": 0.50,
            "pertussis": 0.90,
            "diphtheria": 0.95,
            "cholera": 0.05,
            "polio": 0.95,
        }
        if param_name == "vaccination_coverage":
            I0 = 10
            E0 = 20
            S0 = population * (1 - val / 100)
            R0_pop = population * (val / 100)
            state = [S0, E0, I0, R0_pop]
        else:
            imm = INIT_IMM[disease_key]
            S0 = population * (1 - imm)
            I0 = 10
            E0 = 20
            R0_pop = population - S0 - E0 - I0
            state = [S0, E0, I0, R0_pop]

        t = np.linspace(0, 365, 366)
        disease = DISEASES[disease_key]
        waning_yrs = disease.get("waning_years", None)
        sa_omega = 1.0 / (waning_yrs * 365) if waning_yrs else 0.0
        sol = odeint(
            seir_ode,
            state,
            t,
            args=(
                params["beta"],
                params["sigma"],
                params["gamma"],
                BIRTH_RATE,
                population,
                sa_omega,
            ),
            mxstep=10000,
        )

        peak_I = np.max(np.maximum(sol[:, 2], 0))
        total_cases = np.sum(
            params["beta"] * np.maximum(sol[:, 0], 0) * np.maximum(sol[:, 2], 0) / population
        )

        results.append(
            {
                "param_value": val,
                "R_eff": params["R_eff"],
                "peak_prevalence": peak_I / population * 100,
                "total_incidence": total_cases,
            }
        )

    return pd.DataFrame(results)


def run_intervention_scenario(disease_key, years, population):
    """
    Compare:
      1. Status quo (observed war parameters)
      2. No intervention (parameters worsen without response)
      3. Enhanced response (WHO/UNICEF targets)
    """
    # Status quo — use actual data
    df_status_quo = run_simulation(
        disease_key, years, population, scenario="national", initial_infected=10
    )
    df_status_quo["intervention"] = "Status quo"

    # Save/restore and modify for no-intervention
    orig_hd = dict(HEALTHCARE_DISRUPTION)
    orig_wash = dict(WASH_DEFICIT)
    orig_vax = {k: dict(v) for k, v in VACCINATION.items()}

    # No intervention: worse trajectory
    for y in range(2022, 2027):
        HEALTHCARE_DISRUPTION[y] = min(orig_hd.get(y, 0.05) * 1.5, 0.25)
        WASH_DEFICIT[y] = min(orig_wash.get(y, 0.05) * 2.0, 0.30)
        for vk in VACCINATION:
            if y in VACCINATION[vk]:
                VACCINATION[vk][y] = max(VACCINATION[vk][y] - 15, 20)

    df_no_interv = run_simulation(
        disease_key, years, population, scenario="national", initial_infected=10
    )
    df_no_interv["intervention"] = "No intervention"

    # Restore
    HEALTHCARE_DISRUPTION.update(orig_hd)
    WASH_DEFICIT.update(orig_wash)
    for vk in orig_vax:
        VACCINATION[vk].update(orig_vax[vk])

    # Enhanced response
    for y in range(2022, 2027):
        HEALTHCARE_DISRUPTION[y] = max(orig_hd.get(y, 0.05) * 0.5, 0.01)
        WASH_DEFICIT[y] = max(orig_wash.get(y, 0.05) * 0.5, 0.01)
        for vk in VACCINATION:
            if y in VACCINATION[vk]:
                VACCINATION[vk][y] = min(VACCINATION[vk][y] + 5, 98)

    df_enhanced = run_simulation(
        disease_key, years, population, scenario="national", initial_infected=10
    )
    df_enhanced["intervention"] = "Enhanced response"

    # Restore
    HEALTHCARE_DISRUPTION.update(orig_hd)
    WASH_DEFICIT.update(orig_wash)
    for vk in orig_vax:
        VACCINATION[vk].update(orig_vax[vk])

    return pd.concat([df_status_quo, df_no_interv, df_enhanced], ignore_index=True)


def save_parameter_table():
    """Save comprehensive parameter table for publication."""
    rows = []
    years = [2014, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

    for dk in DISEASES:
        disease = DISEASES[dk]
        for y in years:
            p = compute_effective_params(dk, y)
            vax_key = disease["vaccine_key"]
            vax = VACCINATION.get(vax_key, {}).get(y, None) if vax_key else None
            rows.append(
                {
                    "Disease": disease["name"],
                    "Year": y,
                    "R0_base": disease["R0"],
                    "R_eff": round(p["R_eff"], 2),
                    "beta_eff": round(p["beta"], 4),
                    "gamma_eff": round(p["gamma"], 4),
                    "sigma": round(p["sigma"], 4),
                    "Vaccination_%": vax,
                    "Displacement_%": round(p["displacement"] * 100, 1),
                    "WASH_deficit_%": round(p["wash_deficit"] * 100, 1),
                    "Healthcare_disruption_%": round(p["healthcare_disruption"] * 100, 1),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "seir_parameters.csv", index=False)
    print(f"  ✓ Saved {DATA / 'seir_parameters.csv'}")
    return df


def calibrate_measles():
    """
    Calibrate model against observed measles data 2017-2019.
    Adjust reporting fraction to match 115K observed total.
    Returns calibration summary.
    """
    years = list(range(2014, 2027))
    df = run_simulation("measles", years, POP_2024, initial_infected=1)

    # Extract modeled cumulative new infections per year
    model_yearly = {}
    for y in years:
        yr_data = df[df["year"] == y]
        # Sum daily new infections
        yearly_total = yr_data["new_infections"].sum()
        model_yearly[y] = yearly_total

    observed = OBSERVED_CASES["measles"]

    # Find reporting fraction that best matches 2017-2019 total
    obs_total_17_19 = sum(observed[y] for y in [2017, 2018, 2019])
    model_total_17_19 = sum(model_yearly[y] for y in [2017, 2018, 2019])

    if model_total_17_19 > 0:
        calibrated_rf = obs_total_17_19 / model_total_17_19
    else:
        calibrated_rf = REPORTING_FRACTION["measles"]

    # Build calibration table
    rows = []
    for y in years:
        modeled_raw = model_yearly[y]
        modeled_reported = modeled_raw * calibrated_rf
        obs = observed.get(y, float("nan"))
        estimated = ESTIMATED_CASES["measles"].get(y, float("nan"))
        ratio = modeled_reported / obs if obs > 0 else None
        rows.append(
            {
                "Year": y,
                "Observed_reported": obs,
                "Estimated_not_observed": estimated,
                "Modeled_total_infections": int(modeled_raw),
                "Reporting_fraction": round(calibrated_rf, 4),
                "Modeled_reported_cases": int(modeled_reported),
                "Model_Obs_ratio": round(ratio, 2) if ratio else None,
            }
        )

    cal_df = pd.DataFrame(rows)
    cal_df.to_csv(DATA / "calibration_measles.csv", index=False)
    print(f"  ✓ Calibrated reporting fraction: {calibrated_rf:.4f}")
    print(f"  ✓ Saved {DATA / 'calibration_measles.csv'}")
    return cal_df, calibrated_rf
