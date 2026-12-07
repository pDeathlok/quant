"""Economic constraints must not silently manufacture fractional/missing legs."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))
from audit_index_futures_economics import CONFIGS, requirement


def test_integer_configuration_space():
    assert CONFIGS.shape == (33, 4)
    assert len({tuple(x) for x in CONFIGS}) == 33
    assert np.all(np.abs(CONFIGS).sum(axis=1) <= 2)
    assert np.all(np.isin(CONFIGS, [-1, 0, 1]))


def test_short_adverse_move_increases_margin():
    n, stress = np.array([1_000_000.]), np.array([.05])
    long = requirement(n, np.array([1]), stress, .15, .00012536)
    short = requirement(n, np.array([-1]), stress, .15, .00012536)
    np.testing.assert_allclose(long, [150125.36, 240750.36])
    np.testing.assert_allclose(short, [150125.36, 259500.36])


def test_missing_inactive_leg_does_not_block_cash_but_active_leg_fails():
    nan = np.array([np.nan])
    assert requirement(nan, np.array([0]), nan, .15, .0001) == (0., 0.)
    assert np.isnan(requirement(nan, np.array([1]), nan, .15, .0001)).all()
    both = requirement(np.array([1e6, np.nan]), np.array([1, 0]),
                       np.array([.05, np.nan]), .15, .00012536)
    np.testing.assert_allclose(both, [150125.36, 240750.36])
