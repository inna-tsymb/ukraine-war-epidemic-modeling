"""Epidemiological, demographic and war-impact parameters (data only)."""

POP_2021 = 41_000_000  # pre-invasion (State Statistics Service)

POP_2022 = 37_000_000  # wartime estimate excl. occupied territories
POP_2024 = 36_000_000  # continued decline

BIRTH_RATE = 7.3 / 1000 / 365  # per capita per day (2023 est.)

DEATH_RATE = 14.8 / 1000 / 365  # per capita per day

DISEASES = {
    "measles": {
        "name": "Measles",
        "name_uk": "Кір",
        "R0": 15.0,  # basic reproduction number
        "sigma": 1 / 10,  # 1/latent period (days): ~10 days
        "gamma": 1 / 8,  # 1/infectious period (days): ~8 days
        "cfr": 0.001,  # case fatality rate (baseline, with treatment)
        "cfr_disrupted": 0.03,  # CFR when healthcare disrupted
        "vaccine_key": "MCV1",
        "waning_years": None,  # lifelong immunity after infection
    },
    "hepatitis_a": {
        "name": "Hepatitis A",
        "name_uk": "Гепатит А",
        "R0": 3.0,  # moderate, fecal-oral
        "sigma": 1 / 28,  # long incubation: ~28 days
        "gamma": 1 / 14,  # infectious ~14 days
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
        "sigma": 1 / 8,  # incubation ~7-10 days
        "gamma": 1 / 21,  # infectious ~21 days (long shedding)
        "cfr": 0.001,
        "cfr_disrupted": 0.01,
        "vaccine_key": "DTP3",
        "waning_years": 25,  # pertussis immunity wanes ~6-10 years
        "baseline_infra_factor": 0.35,  # hygiene + subclinical boosting + partial cell-mediated immunity
    },
    "diphtheria": {
        "name": "Diphtheria",
        "name_uk": "Дифтерія",
        "R0": 3.0,  # Truelove et al. 2020: R₀ 1.7-4.3; Matsuyama 2018: 7.2 in refugee camp
        "sigma": 1 / 1.4,  # Truelove et al. 2020: median incubation 1.4 days
        "gamma": 1 / 18.5,  # Truelove et al. 2020: mean colonization 18.5 days (untreated)
        "cfr": 0.05,  # 5% baseline CFR with treatment
        "cfr_disrupted": 0.15,  # up to 15% without antitoxin
        "vaccine_key": "DTP3",  # shares DTP3 with pertussis
        "waning_years": 25,  # toxoid immunity ~10 years without booster
        "baseline_infra_factor": 0.5,  # modern hygiene + partial cell-mediated immunity
    },
    "cholera": {
        "name": "Cholera",
        "name_uk": "Холера",
        "R0": 1.5,  # Effective R₀ for population with baseline water treatment (Mukandavire 2011: 1.5-4.0)
        "sigma": 1 / 1.4,  # incubation 0.5-5 days, median ~1.4
        "gamma": 1 / 5,  # infectious ~4-7 days
        "cfr": 0.01,  # <1% with ORT
        "cfr_disrupted": 0.05,  # up to 5% without IV rehydration
        "vaccine_key": None,  # no routine OCV in Ukraine
        "waning_years": 5,  # cholera immunity ~3-5 years
        "baseline_infra_factor": 0.3,  # modern water treatment reduces transmission ~70%
    },
    "polio": {
        "name": "Poliomyelitis",
        "name_uk": "Поліомієліт",
        "R0": 6.0,  # range 5-7 for cVDPV2; Wild type 4-12
        "sigma": 1 / 10,  # incubation 7-14 days
        "gamma": 1 / 21,  # fecal shedding 2-6 weeks
        "cfr": 0.005,  # ~0.5% paralytic of all infections; ~5% of paralytic fatal
        "cfr_disrupted": 0.02,  # higher in malnourished/unvaccinated
        "vaccine_key": "Pol3",
        "waning_years": None,  # lifelong (IPV/OPV)
    },
}

# Sensitivity analysis: shorter, literature-based durations of immunity (years) that replace the
# main-analysis "waning_years" above. With these values pertussis and diphtheria epidemics
# become explosive (see ml/waning.py), so they are reported as a sensitivity analysis only.
WANING_SENSITIVITY_YEARS = {"pertussis": 8, "diphtheria": 10, "cholera": 3}

VACCINATION = {
    "MCV1": {
        2014: 57,
        2015: 45,
        2016: 42,
        2017: 86,
        2018: 91,
        2019: 93,
        2020: 82,
        2021: 87,
        2022: 73,
        2023: 92,
        2024: 93,
        2025: 90,
    },
    "DTP3": {
        2014: 23,
        2015: 23,
        2016: 20,
        2017: 50,
        2018: 69,
        2019: 80,
        2020: 80,
        2021: 83,
        2022: 65,
        2023: 84,
        2024: 86,
        2025: 84,
    },
    "Pol3": {
        # WUENIC polio3 coverage Ukraine — historically low, cVDPV2 outbreak 2021
        2014: 23,
        2015: 23,
        2016: 20,
        2017: 50,
        2018: 70,
        2019: 78,
        2020: 80,
        2021: 83,
        2022: 55,
        2023: 80,
        2024: 84,
        2025: 82,
    },
}


# --- IOM displacement data (fraction of population displaced) ---
DISPLACEMENT = {
    # year: fraction of population internally displaced
    2014: 1_800_000 / POP_2021,  # Donbas conflict
    2015: 1_600_000 / POP_2021,
    2016: 1_600_000 / POP_2021,
    2017: 1_500_000 / POP_2021,
    2018: 1_500_000 / POP_2021,
    2019: 1_400_000 / POP_2021,
    2020: 1_400_000 / POP_2021,
    2021: 1_400_000 / POP_2021,
    2022: 7_700_000 / POP_2022,  # peak March-May 2022
    2023: 5_100_000 / POP_2022,
    2024: 3_600_000 / POP_2024,
    2025: 3_500_000 / POP_2024,
    2026: 3_390_000 / POP_2024,  # IOM Jan 2026
}


# --- Healthcare facility disruption (HeRAMS) ---
# Fraction of facilities non-functioning or destroyed
HEALTHCARE_DISRUPTION = {
    2014: 0.02,
    2015: 0.02,
    2016: 0.02,
    2017: 0.02,
    2018: 0.02,
    2019: 0.02,
    2020: 0.03,
    2021: 0.03,
    2022: 0.06,  # estimated from early conflict
    2023: 0.05,  # HeRAMS partial data
    2024: 0.049,  # HeRAMS: 4.9% destroyed+non-functioning
    2025: 0.074,  # HeRAMS: 7.4% destroyed+non-functioning
    2026: 0.08,  # projected continuation
}


# --- WASH deficit (fraction of facilities with inadequate water) ---
# Critical for hepatitis A; derived from HeRAMS WASH 2026
WASH_DEFICIT = {
    2014: 0.02,
    2015: 0.02,
    2016: 0.02,
    2017: 0.02,
    2018: 0.02,
    2019: 0.02,
    2020: 0.03,
    2021: 0.03,
    2022: 0.10,  # invasion shock — Mariupol, east
    2023: 0.12,  # Kakhovka dam destruction June 2023
    2024: 0.04,  # HeRAMS: 4% not fully available (national)
    2025: 0.04,  # stable nationally
    2026: 0.06,  # HeRAMS 2026: 6% no data/not available
    # NOTE: regional variation extreme — Donetska 72% deficit
}


# --- WASH deficit for FRONTLINE oblasts (Donetska, Khersonska, etc.) ---
WASH_DEFICIT_FRONTLINE = {
    2014: 0.03,
    2015: 0.03,
    2016: 0.03,
    2017: 0.03,
    2018: 0.03,
    2019: 0.03,
    2020: 0.04,
    2021: 0.04,
    2022: 0.30,
    2023: 0.45,  # post-Kakhovka
    2024: 0.50,  # HeRAMS: Donetska 72%, Khersonska 45%
    2025: 0.55,
    2026: 0.60,  # HeRAMS 2026: Donetska water avail. only 28%
}


# --- Infrastructure damage (World Bank RDNA, cumulative $ billions) ---
# Each report is assigned to the year in which its coverage period ends:
# RDNA1 (Feb-Jun 2022) -> 2022, RDNA3 (to Dec 2023) -> 2023, RDNA4 (to Dec 2024) -> 2024.
INFRA_DAMAGE_BN = {
    2022: 97,
    2023: 152,
    2024: 176,
}
# RDNA2 covers Feb 2022 - Feb 2023, which ends mid-year, so it is kept as a separate series.
INFRA_DAMAGE_RDNA2_FEB2023_BN = 135


# --- WHO SSA attacks on healthcare ---
ATTACKS_ON_HEALTH = {
    2022: 707,
    2023: 339,
    2024: 594,
    2025: 712,
    2026: 186,  # partial
}


# Fraction immune at the start of the simulation (before vaccination decline)
INITIAL_IMMUNITY = {
    "measles": 0.945,  # Soviet-era high coverage; R_eff starts <1, crosses threshold ~2016-2017
    "hepatitis_a": 0.50,  # natural immunity only, no routine vaccination
    "pertussis": 0.90,  # moderate DTP coverage, waning immunity
    "diphtheria": 0.95,  # higher than pertussis: toxoid immunity more durable
    "cholera": 0.05,  # minimal natural immunity; no prior vaccination
    "polio": 0.95,  # moderate from historical OPV campaigns, but waning
}


# Observed reported measles cases in Ukraine (PHC Form №1 / WHO)
OBSERVED_CASES = {
    "measles": {
        2014: 100,  # low endemic
        2015: 139,  # low endemic
        2016: 90,  # record low
        2017: 4_782,  # outbreak start
        2018: 53_218,  # peak (WHO/ECDC)
        2019: 57_282,  # continued peak; total 2017-2019 > 115,000
        # 2020-2022: no observed data (gap).
        # 2023-2024: PHC Form 1, 12 months (data/phc_form1_ukraine_2023_2026.csv).
        # 2025 has only 5 months in Form 1 (955 cases), so it is not a full-year observation.
        2023: 65,
        2024: 433,
    },
}


# Measles values that are NOT observed counts: legacy / ECDC-based / projected figures, kept
# separate from OBSERVED_CASES and never used for calibration. Values for 2020-2022 have no
# verified source; 2023 conflicts with PHC Form 1 (65).
ESTIMATED_CASES = {
    "measles": {
        2020: 782,  # legacy, unverified
        2021: 46,  # legacy, unverified
        2022: 192,  # legacy, unverified
        2023: 6_025,  # legacy ("PHC"), conflicts with Form 1
        2024: 15_467,  # estimated from ECDC
        2025: 20_000,  # estimated
        2026: 25_000,  # projected (ECDC: INCREASE trend)
    },
}


# Reporting fraction: fraction of SEIR infections that are reported
# Measles: many subclinical/mild cases not reported; estimated 5-15%
REPORTING_FRACTION = {
    "measles": 0.08,  # ~8% — calibrated to match 115K in 2017-2019
    "hepatitis_a": 0.10,  # ~10% — many asymptomatic in children
    "pertussis": 0.05,  # ~5% — often undiagnosed in adults
    "diphtheria": 0.95,  # ~30% — more severe symptoms → higher detection
    "cholera": 0.25,  # ~25% — symptomatic cases usually reported
    "polio": 0.01,  # ~1% — only paralytic cases detected; 99% asymptomatic
}
