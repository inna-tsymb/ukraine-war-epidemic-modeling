import pandas as pd

from epimodel.ml import advanced, classical
from epimodel.ml.features import FEATURE_BASE, war_period


def test_war_period_boundaries():
    assert [war_period(y) for y in (2014, 2019, 2020, 2021, 2022, 2023, 2026)] == [
        0,
        0,
        1,
        1,
        2,
        3,
        3,
    ]


def test_classical_and_pooled_training_data_agree():
    a = classical.build_training_data()
    b = advanced.build_pooled_data()
    shared = ["disease", "year", *FEATURE_BASE, "war_period", "reported_cases"]
    pd.testing.assert_frame_equal(a[shared], b[shared])
    assert "disease_code" in b.columns and "total_infections" in a.columns


def test_classical_and_pooled_scenario_features_agree():
    a = classical.build_scenario_features("measles", "escalation")
    b = advanced.build_scenario_features_pooled("measles", "escalation")
    pd.testing.assert_frame_equal(a, b.drop(columns="disease_code"))
