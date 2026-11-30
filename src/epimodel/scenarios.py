"""Shared time ranges and forecast scenarios (2027-2035) used by SEIR forecasts and ML."""



HIST_YEARS = list(range(2014, 2027))


FORECAST_YEARS = list(range(2027, 2036))


SCENARIOS = {
    "baseline": {
        "name": "Baseline (war continues)",
        "name_uk": "Базовий (війна продовжується)",
        "color": "#E53935",
        "displacement": {y: 0.08 - 0.003 * (y - 2027) for y in FORECAST_YEARS},  # slow decline
        "healthcare_disruption": {y: 0.08 + 0.005 * (y - 2027) for y in FORECAST_YEARS},
        "wash_deficit": {y: 0.06 for y in FORECAST_YEARS},
        "vaccination_modifier": 1.0,  # current trajectory
    },
    "ceasefire": {
        "name": "Ceasefire + Recovery",
        "name_uk": "Припинення вогню + відновлення",
        "color": "#43A047",
        "displacement": {y: max(0.02, 0.08 - 0.01 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: max(0.02, 0.08 - 0.008 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: max(0.02, 0.06 - 0.005 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 1.15,  # improved coverage
    },
    "escalation": {
        "name": "Escalation",
        "name_uk": "Ескалація",
        "color": "#B71C1C",
        "displacement": {y: min(0.20, 0.10 + 0.012 * (y - 2027)) for y in FORECAST_YEARS},
        "healthcare_disruption": {y: min(0.25, 0.10 + 0.015 * (y - 2027)) for y in FORECAST_YEARS},
        "wash_deficit": {y: min(0.30, 0.08 + 0.025 * (y - 2027)) for y in FORECAST_YEARS},
        "vaccination_modifier": 0.80,  # declining coverage
    },
}
