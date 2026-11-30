#!/usr/bin/env python3
"""
SEIR Epidemic Modeling: Impact of War-Related Infrastructure Destruction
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

Author: Kucherova I.B.
"""

import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from pathlib import Path
import json

OUT = Path("outputs")
DATA = Path("data")
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════
# A. POPULATION & DEMOGRAPHIC PARAMETERS
# ══════════════════════════════════════════════════════════════

POP_2021 = 41_000_000   # pre-invasion (State Statistics Service)
POP_2022 = 37_000_000   # wartime estimate excl. occupied territories
POP_2024 = 36_000_000   # continued decline

BIRTH_RATE = 7.3 / 1000 / 365   # per capita per day (2023 est.)
DEATH_RATE = 14.8 / 1000 / 365  # per capita per day

# ══════════════════════════════════════════════════════════════
# B. DISEASE-SPECIFIC PARAMETERS (baseline, no war)
# ══════════════════════════════════════════════════════════════

DISEASES = {
    "measles": {
        "name": "Measles",
        "name_uk": "Кір",
        "R0": 15.0,          # basic reproduction number
        "sigma": 1 / 10,     # 1/latent period (days): ~10 days
        "gamma": 1 / 8,      # 1/infectious period (days): ~8 days
        "cfr": 0.001,        # case fatality rate (baseline, with treatment)
        "cfr_disrupted": 0.03,  # CFR when healthcare disrupted
        "vaccine_key": "MCV1",
        "waning_years": None,  # lifelong immunity after infection
    },
    "hepatitis_a": {
        "name": "Hepatitis A",
        "name_uk": "Гепатит А",
        "R0": 3.0,           # moderate, fecal-oral
        "sigma": 1 / 28,     # long incubation: ~28 days
        "gamma": 1 / 14,     # infectious ~14 days
        "cfr": 0.003,
        "cfr_disrupted": 0.015,
        "vaccine_key": None,  # no routine hepA vaccination in Ukraine
        "waning_years": None,  # lifelong after infection
        "baseline_infra_factor": 0.4,  # modern sanitation reduces fecal-oral transmission
    },
    "pertussis": {
        "name": "Pertussis",
        "name_uk": "Кашлюк",
        "R0": 5.0,
        "sigma": 1 / 8,      # incubation ~7-10 days
        "gamma": 1 / 21,     # infectious ~21 days (long shedding)
        "cfr": 0.001,
        "cfr_disrupted": 0.01,
        "vaccine_key": "DTP3",
        "waning_years": 25,     # pertussis immunity wanes ~6-10 years
        "baseline_infra_factor": 0.35,  # hygiene + subclinical boosting + partial cell-mediated immunity
    },
    "diphtheria": {
        "name": "Diphtheria",
        "name_uk": "Дифтерія",
        "R0": 3.0,            # Truelove et al. 2020: R₀ 1.7-4.3; Matsuyama 2018: 7.2 in refugee camp
        "sigma": 1 / 1.4,     # Truelove et al. 2020: median incubation 1.4 days
        "gamma": 1 / 18.5,    # Truelove et al. 2020: mean colonization 18.5 days (untreated)
        "cfr": 0.05,          # 5% baseline CFR with treatment
        "cfr_disrupted": 0.15, # up to 15% without antitoxin
        "vaccine_key": "DTP3", # shares DTP3 with pertussis
        "waning_years": 25,    # toxoid immunity ~10 years without booster
        "baseline_infra_factor": 0.5,  # modern hygiene + partial cell-mediated immunity
    },
    "cholera": {
        "name": "Cholera",
        "name_uk": "Холера",
        "R0": 1.5,            # Effective R₀ for population with baseline water treatment (Mukandavire 2011: 1.5-4.0)
        "sigma": 1 / 1.4,     # incubation 0.5-5 days, median ~1.4
        "gamma": 1 / 5,       # infectious ~4-7 days
        "cfr": 0.01,          # <1% with ORT
        "cfr_disrupted": 0.05, # up to 5% without IV rehydration
        "vaccine_key": None,   # no routine OCV in Ukraine
        "waning_years": 5,     # cholera immunity ~3-5 years
        "baseline_infra_factor": 0.3,  # modern water treatment reduces transmission ~70%
    },
    "polio": {
        "name": "Poliomyelitis",
        "name_uk": "Поліомієліт",
        "R0": 6.0,            # range 5-7 for cVDPV2; Wild type 4-12
        "sigma": 1 / 10,      # incubation 7-14 days
        "gamma": 1 / 21,      # fecal shedding 2-6 weeks
        "cfr": 0.005,         # ~0.5% paralytic of all infections; ~5% of paralytic fatal
        "cfr_disrupted": 0.02, # higher in malnourished/unvaccinated
        "vaccine_key": "Pol3",
        "waning_years": None,  # lifelong (IPV/OPV)
    },
}

# ══════════════════════════════════════════════════════════════
# C. VACCINATION COVERAGE (WUENIC 2014-2025)
# ══════════════════════════════════════════════════════════════

VACCINATION = {
    "MCV1": {
        2014: 57, 2015: 45, 2016: 42, 2017: 86, 2018: 91,
        2019: 93, 2020: 82, 2021: 87, 2022: 73, 2023: 92,
        2024: 93, 2025: 90,
    },
    "DTP3": {
        2014: 23, 2015: 23, 2016: 20, 2017: 50, 2018: 69,
        2019: 80, 2020: 80, 2021: 83, 2022: 65, 2023: 84,
        2024: 86, 2025: 84,
    },
    "Pol3": {
        # WUENIC polio3 coverage Ukraine — historically low, cVDPV2 outbreak 2021
        2014: 23, 2015: 23, 2016: 20, 2017: 50, 2018: 70,
        2019: 78, 2020: 80, 2021: 83, 2022: 55, 2023: 80,
        2024: 84, 2025: 82,
    },
}

# ══════════════════════════════════════════════════════════════
# D. WAR-RELATED MODIFIERS (time-varying)
# ══════════════════════════════════════════════════════════════

# --- IOM displacement data (fraction of population displaced) ---
DISPLACEMENT = {
    # year: fraction of population internally displaced
    2014: 1_800_000 / POP_2021,   # Donbas conflict
    2015: 1_600_000 / POP_2021,
    2016: 1_600_000 / POP_2021,
    2017: 1_500_000 / POP_2021,
    2018: 1_500_000 / POP_2021,
    2019: 1_400_000 / POP_2021,
    2020: 1_400_000 / POP_2021,
    2021: 1_400_000 / POP_2021,
    2022: 7_700_000 / POP_2022,   # peak March-May 2022
    2023: 5_100_000 / POP_2022,
    2024: 3_600_000 / POP_2024,
    2025: 3_500_000 / POP_2024,
    2026: 3_390_000 / POP_2024,   # IOM Jan 2026
}

# --- Healthcare facility disruption (HeRAMS) ---
# Fraction of facilities non-functioning or destroyed
HEALTHCARE_DISRUPTION = {
    2014: 0.02, 2015: 0.02, 2016: 0.02, 2017: 0.02,
    2018: 0.02, 2019: 0.02, 2020: 0.03, 2021: 0.03,
    2022: 0.06,  # estimated from early conflict
    2023: 0.05,  # HeRAMS partial data
    2024: 0.049, # HeRAMS: 4.9% destroyed+non-functioning
    2025: 0.074, # HeRAMS: 7.4% destroyed+non-functioning
    2026: 0.08,  # projected continuation
}

# --- WASH deficit (fraction of facilities with inadequate water) ---
# Critical for hepatitis A; derived from HeRAMS WASH 2026
WASH_DEFICIT = {
    2014: 0.02, 2015: 0.02, 2016: 0.02, 2017: 0.02,
    2018: 0.02, 2019: 0.02, 2020: 0.03, 2021: 0.03,
    2022: 0.10,  # invasion shock — Mariupol, east
    2023: 0.12,  # Kakhovka dam destruction June 2023
    2024: 0.04,  # HeRAMS: 4% not fully available (national)
    2025: 0.04,  # stable nationally
    2026: 0.06,  # HeRAMS 2026: 6% no data/not available
    # NOTE: regional variation extreme — Donetska 72% deficit
}

# --- WASH deficit for FRONTLINE oblasts (Donetska, Khersonska, etc.) ---
WASH_DEFICIT_FRONTLINE = {
    2014: 0.03, 2015: 0.03, 2016: 0.03, 2017: 0.03,
    2018: 0.03, 2019: 0.03, 2020: 0.04, 2021: 0.04,
    2022: 0.30,
    2023: 0.45,  # post-Kakhovka
    2024: 0.50,  # HeRAMS: Donetska 72%, Khersonska 45%
    2025: 0.55,
    2026: 0.60,  # HeRAMS 2026: Donetska water avail. only 28%
}

# --- Infrastructure damage (World Bank RDNA, $ billions) ---
INFRA_DAMAGE_BN = {
    2022: 97, 2023: 135, 2024: 152, 2025: 176,
}

# --- WHO SSA attacks on healthcare ---
ATTACKS_ON_HEALTH = {
    2022: 707, 2023: 339, 2024: 594, 2025: 712, 2026: 186,  # partial
}


# ══════════════════════════════════════════════════════════════
# E. SEIR MODEL EQUATIONS
# ══════════════════════════════════════════════════════════════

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
    alpha_wash = (1.5 if disease_key in ("hepatitis_a", "cholera") else
                  0.5 if disease_key == "polio" else 0.1)

    # --- Crowding in shelters/collective centers ---
    crowding = min(displ * 0.5, 0.15)  # capped
    alpha_crowd = (0.4 if disease_key in ("measles", "pertussis", "diphtheria") else
                   0.25 if disease_key == "polio" else 0.1)  # cholera/hepA: 0.1 (WASH-driven)

    # --- Compute effective β ---
    # Baseline WASH factor: for diseases controlled by water infrastructure
    # (cholera), this reduces beta even before war disruption
    infra_baseline = disease.get("baseline_infra_factor", 1.0)
    beta_eff = beta_base * infra_baseline * (1 + alpha_displacement * displ
                            + alpha_wash * wash
                            + alpha_crowd * crowding)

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


# ══════════════════════════════════════════════════════════════
# F. SIMULATION RUNNER
# ══════════════════════════════════════════════════════════════

def run_simulation(disease_key, years, population, scenario="national",
                   initial_infected=10):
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
    INITIAL_IMMUNITY = {
        "measles": 0.945,      # Soviet-era high coverage; R_eff starts <1, crosses threshold ~2016-2017
        "hepatitis_a": 0.50,   # natural immunity only, no routine vaccination
        "pertussis": 0.90,     # moderate DTP coverage, waning immunity
        "diphtheria": 0.95,    # higher than pertussis: toxoid immunity more durable
        "cholera": 0.05,       # minimal natural immunity; no prior vaccination
        "polio": 0.95,         # moderate from historical OPV campaigns, but waning
    }
    base_immunity = INITIAL_IMMUNITY[disease_key]

    # Annual importation rate: simulates stochastic re-introduction
    # from neighboring countries / endemic reservoirs
    ANNUAL_IMPORTATION = {
        "measles": {
            2014: 2, 2015: 3, 2016: 5,
            2017: 500, 2018: 300, 2019: 50,
            2020: 2, 2021: 1,
            2022: 10, 2023: 20, 2024: 30, 2025: 40, 2026: 50,
        },
        "hepatitis_a": 20,
        "pertussis": 15,
        "diphtheria": 2,
        "cholera": 1,
        "polio": {
            2014: 1, 2015: 1, 2016: 1, 2017: 1, 2018: 1, 2019: 1,
            2020: 0, 2021: 2,   # 2021: actual cVDPV2 outbreak
            2022: 5, 2023: 3, 2024: 3, 2025: 4, 2026: 4,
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
        sol = odeint(seir_ode, [S, E, I, R], t,
                     args=(params["beta"], params["sigma"],
                           params["gamma"], mu, N, omega),
                     mxstep=10000)

        for day_idx in range(366):
            day_of_sim = (year - years[0]) * 365 + day_idx
            s_i = max(sol[day_idx, 0], 0)
            i_i = max(sol[day_idx, 2], 0)
            new_cases = params["beta"] * s_i * i_i / N
            cumulative_cases += new_cases
            # True R_eff = R0_modified * (S/N)
            true_R_eff = params["R_eff"] * (s_i / N)
            all_results.append({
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
            })

        current_state = list(sol[-1])

        # --- Catch-up vaccination (post-outbreak campaigns, end-of-year) ---
        catchup_schedule = CATCH_UP_VACCINATION.get(disease_key, {})
        if isinstance(catchup_schedule, dict) and year in catchup_schedule:
            catchup_frac = catchup_schedule[year]
            S_end, E_end, I_end, R_end = current_state
            catchup_moved = max(S_end, 0) * catchup_frac
            current_state = [S_end - catchup_moved, E_end, I_end, R_end + catchup_moved]

    return pd.DataFrame(all_results)


# ══════════════════════════════════════════════════════════════
# G. SENSITIVITY ANALYSIS
# ══════════════════════════════════════════════════════════════

def sensitivity_analysis(disease_key, param_name, values,
                         base_year=2024, population=POP_2024):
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

        INIT_IMM = {"measles": 0.945, "hepatitis_a": 0.50, "pertussis": 0.90, "diphtheria": 0.95, "cholera": 0.05, "polio": 0.95}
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
        sol = odeint(seir_ode, state, t,
                     args=(params["beta"], params["sigma"],
                           params["gamma"], BIRTH_RATE, population,
                           sa_omega),
                     mxstep=10000)

        peak_I = np.max(np.maximum(sol[:, 2], 0))
        total_cases = np.sum(params["beta"] * np.maximum(sol[:, 0], 0)
                             * np.maximum(sol[:, 2], 0) / population)

        results.append({
            "param_value": val,
            "R_eff": params["R_eff"],
            "peak_prevalence": peak_I / population * 100,
            "total_incidence": total_cases,
        })

    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════
# H. SCENARIO COMPARISON (intervention vs no intervention)
# ══════════════════════════════════════════════════════════════

def run_intervention_scenario(disease_key, years, population):
    """
    Compare:
      1. Status quo (observed war parameters)
      2. No intervention (parameters worsen without response)
      3. Enhanced response (WHO/UNICEF targets)
    """
    # Status quo — use actual data
    df_status_quo = run_simulation(disease_key, years, population,
                                  scenario="national", initial_infected=10)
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

    df_no_interv = run_simulation(disease_key, years, population,
                                  scenario="national", initial_infected=10)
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

    df_enhanced = run_simulation(disease_key, years, population,
                                scenario="national", initial_infected=10)
    df_enhanced["intervention"] = "Enhanced response"

    # Restore
    HEALTHCARE_DISRUPTION.update(orig_hd)
    WASH_DEFICIT.update(orig_wash)
    for vk in orig_vax:
        VACCINATION[vk].update(orig_vax[vk])

    return pd.concat([df_status_quo, df_no_interv, df_enhanced],
                     ignore_index=True)


# ══════════════════════════════════════════════════════════════
# I. PLOTTING FUNCTIONS
# ══════════════════════════════════════════════════════════════

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
})

PERIOD_COLORS = {
    "P1: Pre-war": "#2196F3",
    "P2: COVID": "#FF9800",
    "P3: Invasion": "#F44336",
    "P4: War": "#9C27B0",
}

DISEASE_COLORS = {
    "measles": "#E53935",
    "hepatitis_a": "#43A047",
    "pertussis": "#1E88E5",
    "diphtheria": "#8E24AA",
    "cholera": "#00ACC1",
    "polio": "#FF8F00",
}


def plot_seir_dynamics(df, disease_key, title_suffix=""):
    """Plot S, E, I, R compartments over time."""
    disease = DISEASES[disease_key]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    years = sorted(df["year"].unique())

    # --- Top panel: I (infected) ---
    ax = axes[0]
    ax.plot(df["day"], df["I"], color=DISEASE_COLORS[disease_key],
            linewidth=1.5, label="Infected (I)")
    ax.set_ylabel("Number of Infected")
    ax.set_title(f'{disease["name"]} ({disease["name_uk"]}): '
                 f'SEIR Dynamics {years[0]}-{years[-1]} {title_suffix}')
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
            ax.text(day_start + 180, ax.get_ylim()[1] * 0.9, label,
                    ha="center", fontsize=8, color="gray")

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
        axes[0].plot(sub["day"], sub["I"], color=color,
                     linewidth=1.5, label=intervention)
        axes[1].plot(sub["day"], sub["cumulative_cases"], color=color,
                     linewidth=1.5, label=intervention)

    axes[0].set_title(f'{disease["name"]}: Active Infections')
    axes[0].set_ylabel("Infected (I)")
    axes[0].set_xlabel("Day")
    axes[0].legend()
    axes[0].yaxis.set_major_formatter(mticker.EngFormatter())

    axes[1].set_title(f'{disease["name"]}: Cumulative Cases')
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

    plt.suptitle(f'Intervention Scenario Comparison — {disease["name_uk"]}',
                 fontsize=13, y=1.02)
    # Disclaimer: theoretical upper bound
    fig.text(0.5, -0.04,
             "Note: Theoretical upper bounds from deterministic SEIR without "
             "behavioral adaptation, case isolation, or reporting adjustments.",
             ha="center", fontsize=8, style="italic", color="gray")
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

    axes[0].plot(df["param_value"], df["R_eff"],
                 "o-", color=DISEASE_COLORS[disease_key], linewidth=2)
    axes[0].axhline(y=1, color="red", linestyle="--", alpha=0.5)
    axes[0].set_xlabel(param_label)
    axes[0].set_ylabel("R_eff")
    axes[0].set_title(f"R_eff sensitivity")

    axes[1].plot(df["param_value"], df["peak_prevalence"],
                 "s-", color=DISEASE_COLORS[disease_key], linewidth=2)
    axes[1].set_xlabel(param_label)
    axes[1].set_ylabel("Peak Prevalence (%)")
    axes[1].set_title(f"Peak prevalence sensitivity")

    plt.suptitle(f'{disease["name"]}: Sensitivity to {param_label}',
                 fontsize=12, y=1.02)
    plt.tight_layout()
    fname = f"sensitivity_{disease_key}_{param_name}.png"
    plt.savefig(OUT / fname, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {OUT / fname}")
    return df


def plot_R_eff_timeline():
    """Two-panel: (a) Modified R₀ with war modifiers, (b) True R_eff from simulations."""
    years = list(range(2014, 2027))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    # --- Panel A: Modified R₀ (war modifiers on base R₀) ---
    ax = axes[0]
    for dk, color in DISEASE_COLORS.items():
        r0_mods = []
        for y in years:
            p = compute_effective_params(dk, y)
            r0_mods.append(p["R_eff"])
        ax.plot(years, r0_mods, "o-", color=color, linewidth=2,
                markersize=6, label=DISEASES[dk]["name"])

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
        csv_path = DATA / f"seir_simulation_{dk}.csv"
        if csv_path.exists():
            sim = pd.read_csv(csv_path)
            yearly_reff = []
            for y in years:
                yr_data = sim[sim["year"] == y]
                if len(yr_data) > 0:
                    # end-of-year true R_eff
                    yearly_reff.append(yr_data["R_eff"].iloc[-1])
                else:
                    yearly_reff.append(np.nan)
            ax2.plot(years, yearly_reff, "s-", color=color, linewidth=2,
                     markersize=6, label=DISEASES[dk]["name"])

    ax2.axhline(y=1, color="red", linestyle="--", alpha=0.6,
                label="Epidemic threshold (R_eff=1)")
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

    df_nat = run_simulation(disease_key, years, POP_2024,
                            scenario="national", initial_infected=10)
    df_front = run_simulation(disease_key, years, 3_000_000,
                              scenario="frontline", initial_infected=10)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_nat["day"], df_nat["I"],
            color=DISEASE_COLORS[disease_key], linewidth=1.5,
            label="National average")
    ax.plot(df_front["day"], df_front["I"],
            color="darkred", linewidth=1.5, linestyle="--",
            label="Frontline oblasts (Donetska, Khersonska)")

    ax.set_ylabel("Infected (I)")
    ax.set_title(f'{disease["name"]} ({disease["name_uk"]}): '
                 f'National vs Frontline Oblasts')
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


# ══════════════════════════════════════════════════════════════
# J. PARAMETER SUMMARY TABLE
# ══════════════════════════════════════════════════════════════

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
            rows.append({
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
                "Healthcare_disruption_%": round(
                    p["healthcare_disruption"] * 100, 1),
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "seir_parameters.csv", index=False)
    print(f"  ✓ Saved {DATA / 'seir_parameters.csv'}")
    return df


# ══════════════════════════════════════════════════════════════
# K. CALIBRATION MODULE
# ══════════════════════════════════════════════════════════════

# Observed reported measles cases in Ukraine (PHC Form №1 / WHO)
OBSERVED_CASES = {
    "measles": {
        2014: 100,       # low endemic
        2015: 139,       # low endemic
        2016: 90,        # record low
        2017: 4_782,     # outbreak start
        2018: 53_218,    # peak (WHO/ECDC)
        2019: 57_282,    # continued peak; total 2017-2019 > 115,000
        2020: 782,       # COVID suppression
        2021: 46,        # COVID + residual immunity
        2022: 192,       # invasion disruption
        2023: 6_025,     # resurgence (PHC)
        2024: 15_467,    # estimated from ECDC
        2025: 20_000,    # estimated
        2026: 25_000,    # projected (ECDC: INCREASE trend)
    },
}

# Reporting fraction: fraction of SEIR infections that are reported
# Measles: many subclinical/mild cases not reported; estimated 5-15%
REPORTING_FRACTION = {
    "measles": 0.08,       # ~8% — calibrated to match 115K in 2017-2019
    "hepatitis_a": 0.10,   # ~10% — many asymptomatic in children
    "pertussis": 0.05,     # ~5% — often undiagnosed in adults
    "diphtheria": 0.95,    # ~30% — more severe symptoms → higher detection
    "cholera": 0.25,       # ~25% — symptomatic cases usually reported
    "polio": 0.01,         # ~1% — only paralytic cases detected; 99% asymptomatic
}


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

    REPORTING_FRACTION["measles"] = calibrated_rf

    # Build calibration table
    rows = []
    for y in years:
        modeled_raw = model_yearly[y]
        modeled_reported = modeled_raw * calibrated_rf
        obs = observed.get(y, None)
        ratio = modeled_reported / obs if obs and obs > 0 else None
        rows.append({
            "Year": y,
            "Observed_reported": obs,
            "Modeled_total_infections": int(modeled_raw),
            "Reporting_fraction": round(calibrated_rf, 4),
            "Modeled_reported_cases": int(modeled_reported),
            "Model_Obs_ratio": round(ratio, 2) if ratio else None,
        })

    cal_df = pd.DataFrame(rows)
    cal_df.to_csv(DATA / "calibration_measles.csv", index=False)
    print(f"  ✓ Calibrated reporting fraction: {calibrated_rf:.4f}")
    print(f"  ✓ Saved {DATA / 'calibration_measles.csv'}")
    return cal_df, calibrated_rf


def plot_calibration(cal_df):
    """Plot observed vs modeled reported cases."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    years = cal_df["Year"].values
    obs = cal_df["Observed_reported"].values
    mod = cal_df["Modeled_reported_cases"].values

    # --- Panel A: Time series comparison ---
    ax = axes[0]
    ax.bar(years - 0.2, obs, width=0.4, color="#E53935", alpha=0.8,
           label="Observed (reported)")
    ax.bar(years + 0.2, mod, width=0.4, color="#1E88E5", alpha=0.8,
           label="Modeled (adjusted)")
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
            ax2.annotate(str(y), (obs[i], mod[i]), fontsize=7,
                         xytext=(5, 5), textcoords="offset points")

    # Perfect fit line
    max_val = max(np.max(obs[mask]), np.max(mod[mask]))
    ax2.plot([0, max_val], [0, max_val], "k--", alpha=0.5,
             label="Perfect fit (1:1)")
    ax2.set_xlabel("Observed Reported Cases")
    ax2.set_ylabel("Modeled Reported Cases")
    ax2.set_title("(b) Model Validation Scatter")
    ax2.legend()
    ax2.yaxis.set_major_formatter(mticker.EngFormatter())
    ax2.xaxis.set_major_formatter(mticker.EngFormatter())

    plt.suptitle(f'Measles Model Calibration — Reporting Fraction = '
                 f'{REPORTING_FRACTION["measles"]:.3f}', fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "calibration_measles.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  ✓ Saved {OUT / 'calibration_measles.png'}")


# ══════════════════════════════════════════════════════════════
# L. MAIN EXECUTION
# ══════════════════════════════════════════════════════════════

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


if __name__ == "__main__":
    main()