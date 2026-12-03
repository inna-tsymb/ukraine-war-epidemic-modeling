"""End-to-end regression: the full pipeline must reproduce the saved reference results.

If a change to model output is intentional, run ``python tests/regenerate_golden.py``
and review the diff in tests/golden/ before committing.
"""

import pandas as pd
import pytest
from golden_support import (
    DIGEST,
    GOLDEN,
    PLATFORM_DEPENDENT,
    R2_ATOL_OFF_PLATFORM,
    R2_COLUMNS,
    TABLES,
    assert_same_structure,
    current_platform,
    golden_platform,
    run_pipeline,
    simulation_digest,
)

pytestmark = pytest.mark.golden


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return run_pipeline(tmp_path_factory.mktemp("home"))


@pytest.mark.parametrize("name", TABLES)
def test_table_matches_golden(data_dir, name):
    actual = pd.read_csv(data_dir / f"{name}.csv")
    expected = pd.read_csv(GOLDEN / f"{name}.csv")
    if name in PLATFORM_DEPENDENT and current_platform() != golden_platform():
        # Gradient Boosting values differ across CPUs: structure plus a loose R2 check.
        assert_same_structure(actual, expected)
        for col in R2_COLUMNS:
            if col in expected.columns:
                diff = (actual[col] - expected[col]).abs().max()
                assert diff <= R2_ATOL_OFF_PLATFORM, f"{col} differs by {diff:.3f}"
    else:
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-9)


def test_simulations_match_golden_digest(data_dir):
    actual = simulation_digest(data_dir)
    expected = pd.read_csv(GOLDEN / DIGEST)
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-9)
