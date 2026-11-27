import json

import numpy as np
import pytest

from retail_forecast.decision.inventory import Inventory
from retail_forecast.decision.reorder import reorder_quantity, stockout_flag


# -- reorder rule -------------------------------------------------------------
def test_reorder_hand_examples():
    q90 = np.array([
        [1.0] * 10 + [0.0],               # need 10 (L+R = 3+7)
        [2.0] * 10 + [99.0],              # need 20; columns past L+R ignored
        [0.5] * 10 + [0.0],               # need 5
        [1.2] * 10 + [0.0],               # need 12.000000x -> 12, not 13
    ])
    qty = reorder_quantity(q90, on_hand=np.array([4, 25, 0, 0]),
                           on_order=np.array([0, 0, 2.5, 0]), lead_time=3, review=7)
    # 10-4 = 6; 20-25 clipped to 0; ceil(5-0-2.5) = 3; 12
    assert qty.tolist() == [6, 0, 3, 12]
    assert qty.dtype.kind == "i"


def test_reorder_on_order_counts_and_ceil():
    q90 = np.array([[0.3, 0.3, 0.3, 0.3]])
    assert reorder_quantity(q90, 0, 0, 1, 3).tolist() == [2]        # ceil(1.2)
    assert reorder_quantity(q90, 0, 1, 1, 3).tolist() == [1]        # ceil(0.2)
    assert reorder_quantity(q90, 1, 1, 1, 3).tolist() == [0]        # clipped at 0


def test_reorder_needs_enough_horizon():
    with pytest.raises(ValueError):
        reorder_quantity(np.ones((2, 5)), 0, 0, 3, 7)


def test_stockout_flag():
    q90 = np.array([[1, 1, 1, 9], [2, 2, 2, 0], [0, 0, 0, 5]], dtype=float)
    flag = stockout_flag(q90, on_hand=np.array([2, 6, 0]), lead_time=3)
    # lead-time demand 3, 6, 0 -> 2<3 True, 6<6 False, 0<0 False
    assert flag.tolist() == [True, False, False]


# -- inventory ----------------------------------------------------------------
def test_initial_stock_is_ceil_of_cover():
    sales = np.zeros((2, 40))
    sales[0, -28:] = 1.0           # mean 1   -> 14
    sales[1, -28:-14] = 1.0        # mean 0.5 -> 7
    sales[1, 0] = 100.0            # outside the 28-day window
    inv = Inventory.initial(sales, 14)
    assert inv.on_hand.tolist() == [14.0, 7.0]
    assert Inventory.initial(sales, 3).on_hand.tolist() == [3.0, 2.0]  # ceil(1.5)


def test_order_arrives_at_t_plus_lead_time_not_before():
    inv = Inventory(on_hand=np.array([0.0, 0.0]))
    inv.place(10, np.array([5, 0]), lead_time=3)
    assert inv.on_order.tolist() == [5.0, 0.0]
    for day in (11, 12):
        assert inv.receive(day).sum() == 0
        s = inv.consume(np.array([1.0, 0.0]))
        assert s.stockout.tolist() == [True, False]  # zero demand is not a stockout
    assert inv.receive(13).tolist() == [5.0, 0.0]
    assert inv.on_order.tolist() == [0.0, 0.0]
    s = inv.consume(np.array([1.0, 0.0]))
    assert not s.stockout.any()
    assert inv.on_hand.tolist() == [4.0, 0.0]


def test_zero_orders_are_not_pending():
    inv = Inventory(on_hand=np.array([1.0]))
    inv.place(1, np.array([0]), lead_time=2)
    assert inv.pending == []


def test_lost_sales_accounting():
    inv = Inventory(on_hand=np.array([5.0, 3.0, 0.0, 2.0]))
    demand = np.array([3.0, 7.0, 0.0, 2.0])
    s = inv.consume(demand)
    assert s.met.tolist() == [3.0, 3.0, 0.0, 2.0]
    assert s.lost.tolist() == [0.0, 4.0, 0.0, 0.0]
    np.testing.assert_allclose(s.met + s.lost, demand)
    assert s.stockout.tolist() == [False, True, False, False]  # exactly enough is no stockout
    assert s.on_hand_end.tolist() == [2.0, 0.0, 0.0, 0.0]
    assert inv.on_hand.tolist() == s.on_hand_end.tolist()
    assert s.n_stockouts == 1


def test_json_round_trip():
    inv = Inventory(on_hand=np.array([3.0, 0.0, 7.5]))
    inv.place(4, np.array([1, 2, 0]), 3)
    inv.place(11, np.array([0, 5, 5]), 3)
    text = json.dumps(inv.to_dict())
    back = Inventory.from_dict(json.loads(text))
    np.testing.assert_array_equal(back.on_hand, inv.on_hand)
    assert [d for d, _ in back.pending] == [7, 14]
    np.testing.assert_array_equal(back.on_order, inv.on_order)
    # behaves identically afterwards
    assert back.receive(7).tolist() == inv.receive(7).tolist()
    np.testing.assert_array_equal(back.on_hand, inv.on_hand)
