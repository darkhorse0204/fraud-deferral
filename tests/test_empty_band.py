"""Empty review band (a_i >= b_i): the per-event policy must fall back to the cost-optimal binary threshold
C_FP / (C_FN + C_FP) = m / (1 + m), not to the lower review threshold a_i. Added in response to review (Reviewer 2, comment 3)."""
import numpy as np
import pytest

from src.evaluation.metrics import Costs, chow_thresholds
from src.policies import amount_policies as AP


def test_reviewer_example_is_blocked():
    # Study 3 primary cell: c_r = 3 EUR, m = 0.25. A = 10 EUR, p = 0.25:
    # expected costs approve 2.50, block 1.875, review 3.00 -> block is optimal.
    c = AP.AmountCosts(3.0, 0.25)
    a, b, empty = AP.band(np.array([10.0]), c)
    assert empty[0]
    assert a[0] == pytest.approx(0.2) and b[0] == pytest.approx(0.2)
    assert AP._acts(np.array([0.25]), a, b)[0] == AP.BLOCK


@pytest.mark.parametrize("cr", [1.0, 3.0, 10.0])
@pytest.mark.parametrize("m", [0.05, 0.25, 1.0])
def test_band_action_is_minimum_cost_including_empty_band(cr, m):
    rng = np.random.default_rng(0)
    A = np.exp(rng.uniform(np.log(0.01), np.log(5000.0), 20000))
    p = rng.uniform(0.0, 1.0, 20000)
    c = AP.AmountCosts(cr, m)
    a, b, empty = AP.band(A, c)
    assert empty.any() and (~empty).any()
    act = AP._acts(p, a, b)
    exp = np.stack([p * A, np.full_like(A, cr), (1 - p) * m * A], axis=1)
    chosen = exp[np.arange(len(A)), act]
    assert np.all(chosen <= exp.min(axis=1) + 1e-9)


def test_scalar_degenerate_cell_uses_binary_threshold():
    c = Costs(10.0, 1.0)                      # c_r / C_FP = 1: empty band (Study 1 degenerate cells)
    assert c.degenerate
    a, b = chow_thresholds(c)
    assert a == b == pytest.approx(1.0 / 11.0)
