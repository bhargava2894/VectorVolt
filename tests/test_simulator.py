from __future__ import annotations
import pytest
from unittest.mock import patch
from vectorvolt.execution.simulator import simulate_fill, round_trip_cost


def test_fill_long_entry_increases_price():
    with patch("vectorvolt.execution.simulator.random") as mock_rng:
        mock_rng.return_value = 0.5
        fill = simulate_fill(
            price=1000.0, side="LONG", qty=10,
            atr_pct=0.004, volume_ratio=1.5, hour=10, is_spike=False,
        )
    assert fill >= 1000.0


def test_fill_short_entry_decreases_price():
    with patch("vectorvolt.execution.simulator.random") as mock_rng:
        mock_rng.return_value = 0.5
        fill = simulate_fill(
            price=1000.0, side="SHORT", qty=10,
            atr_pct=0.004, volume_ratio=1.5, hour=10, is_spike=False,
        )
    assert fill <= 1000.0


def test_catastrophic_slippage_triggered():
    with patch("vectorvolt.execution.simulator.random") as mock_rng:
        mock_rng.return_value = 0.999
        fill = simulate_fill(
            price=1000.0, side="LONG", qty=10,
            atr_pct=0.020, volume_ratio=4.0, hour=9, is_spike=True,
        )
    assert fill > 1000.0 * 1.015


def test_gap_through_stop_fills_at_next_open():
    fill = simulate_fill(
        price=1000.0, side="LONG", qty=5,
        atr_pct=0.004, volume_ratio=1.0, hour=10, is_spike=False,
        is_exit=True, stop_price=995.0, next_open=990.0,
    )
    assert fill == 990.0


def test_gap_through_stop_short_fills_at_next_open():
    fill = simulate_fill(
        price=1000.0, side="SHORT", qty=5,
        atr_pct=0.004, volume_ratio=1.0, hour=10, is_spike=False,
        is_exit=True, stop_price=1005.0, next_open=1010.0,
    )
    assert fill == 1010.0


def test_round_trip_cost():
    cost = round_trip_cost(price=2000.0, qty=5)
    expected = 20.0 + 20.0 + 0.00025 * 2000.0 * 5
    assert abs(cost - expected) < 1e-6
