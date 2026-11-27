import math

import numpy as np
import pandas as pd
import pytest

from retail_forecast.evaluation.metrics import LEVELS, WRMSSE, coverage, wape


def _tiny():
    meta = pd.DataFrame({"id": ["A_S_1", "B_S_1"], "item_id": ["A", "B"],
                         "dept_id": ["X_1", "Y_1"], "cat_id": ["X", "Y"],
                         "store_id": ["S_1", "S_1"], "state_id": ["S", "S"]})
    sales = np.array([[0, 1, 3, 2], [2, 2, 4, 4]], dtype=np.float32)
    prices = np.array([[9, 9, 1, 1, 1, 1], [9, 9, 2, 2, 2, 2]], dtype=np.float32)
    return meta, sales, prices


def test_wrmsse_hand_computed():
    meta, sales, prices = _tiny()
    w = WRMSSE(meta, sales, prices, weight_days=2)
    y = np.array([[2, 2], [4, 4]], dtype=float)
    yhat = np.array([[1, 3], [4, 6]], dtype=float)
    total, per_level = w.score(y, yhat)

    # Scales start at the first non-zero sale: A = [1,3,2], B = [2,2,4,4], total = [2,3,7,6].
    scale_a, scale_b, scale_t = (4 + 1) / 2, (0 + 4 + 0) / 3, (1 + 16 + 1) / 3
    # Weights: dollar sales of the last 2 training days (prices of days 3-4 only).
    w_a, w_b = (3 + 2) * 1 / 21, (4 + 4) * 2 / 21
    r_a = math.sqrt(((1 ** 2 + 1 ** 2) / 2) / scale_a)
    r_b = math.sqrt(((0 + 2 ** 2) / 2) / scale_b)
    r_t = math.sqrt(((1 ** 2 + 3 ** 2) / 2) / scale_t)
    # total/state/store collapse to one series; the other 9 levels separate A and B.
    expected = (3 * r_t + 9 * (w_a * r_a + w_b * r_b)) / 12
    assert per_level["total"] == pytest.approx(r_t)
    assert per_level["item_store"] == pytest.approx(w_a * r_a + w_b * r_b)
    assert total == pytest.approx(expected, rel=1e-12)


def test_wrmsse_perfect_forecast_is_zero_and_has_12_levels(ds):
    T = ds.last_day - 28
    w = WRMSSE(ds.meta, ds.sales[:, :T], ds.prices)
    y = ds.sales[:, T:]
    total, per_level = w.score(y, y)
    assert total == 0.0
    assert len(per_level) == 12 == len(LEVELS)
    assert list(per_level) == [name for name, _ in LEVELS]
    for name, A, scale, weights in w.levels:
        assert weights.sum() == pytest.approx(1.0)
        assert np.all(scale > 0)
    worse, _ = w.score(y, y + 1)
    assert worse > 0


def test_wrmsse_ignores_leading_zeros_and_old_prices():
    meta, sales, prices = _tiny()
    base = WRMSSE(meta, sales, prices, weight_days=2)
    padded = np.concatenate([np.zeros((2, 5), np.float32), sales], axis=1)
    p2 = np.concatenate([np.full((2, 5), 100.0, np.float32), prices], axis=1)
    other = WRMSSE(meta, padded, p2, weight_days=2)
    y = np.array([[2, 2], [4, 4]], dtype=float)
    yhat = np.array([[1, 3], [4, 6]], dtype=float)
    assert other.score(y, yhat)[0] == pytest.approx(base.score(y, yhat)[0])


def test_wrmsse_rejects_bad_input():
    meta, sales, prices = _tiny()
    w = WRMSSE(meta, sales, prices, weight_days=2)
    with pytest.raises(ValueError):
        w.score(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        w.score(np.zeros((2, 2)), np.full((2, 2), np.nan))


def test_wape():
    assert wape([1, 2, 3, 4], [1, 2, 3, 4]) == 0.0
    assert wape([2, 0, 2], [1, 1, 3]) == pytest.approx(3 / 4)
    assert math.isnan(wape([0, 0], [1, 1]))


def test_coverage_closed_interval():
    y = np.array([0, 1, 2, 3, 4])
    assert coverage(y, np.zeros(5), np.full(5, 2.0)) == pytest.approx(3 / 5)
    assert coverage(y, y, y) == 1.0
    assert coverage(y, y + 0.5, y + 1) == 0.0
