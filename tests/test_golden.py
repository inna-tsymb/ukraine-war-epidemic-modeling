"""End-to-end regression: the full pipeline must reproduce the saved reference results.

If a change to model output is intentional, run ``python tests/regenerate_golden.py``
and review the diff in tests/golden/ before committing.
"""

import pandas as pd
import pytest
from golden_support import DIGEST, GOLDEN, TABLES, run_pipeline, simulation_digest

pytestmark = pytest.mark.golden


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return run_pipeline(tmp_path_factory.mktemp("home"))


@pytest.mark.parametrize("name", TABLES)
def test_table_matches_golden(data_dir, name):
    actual = pd.read_csv(data_dir / f"{name}.csv")
    expected = pd.read_csv(GOLDEN / f"{name}.csv")
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-9)


def test_simulations_match_golden_digest(data_dir):
    actual = simulation_digest(data_dir)
    expected = pd.read_csv(GOLDEN / DIGEST)
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-9)
