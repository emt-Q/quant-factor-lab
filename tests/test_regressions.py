#!/usr/bin/env python3
"""Regression tests for look-ahead and sign bugs (runs with or without pytest).

Usage:
    python tests/test_regressions.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_factor_lab import config as C  # noqa: E402
from quant_factor_lab.backtest import run_backtest  # noqa: E402
from quant_factor_lab.factors import (build_curated_factors,  # noqa: E402
                                      build_mining_candidates, grid_positions,
                                      rebalance_grid)
from quant_factor_lab.synthetic_data import generate_panel  # noqa: E402


def test_backtest_does_not_earn_the_signal_day_return():
    """A position formed at the close of d must not earn d's own return."""
    n_stocks, n_days = 20, 60
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    prices = pd.DataFrame(100.0, index=dates, columns=cols)
    d_pos = 30
    # stock S00 jumps 50% ON the rebalance day, then stays flat
    prices.iloc[d_pos:, 0] = 150.0
    d = dates[d_pos]
    score = pd.DataFrame([np.arange(n_stocks, 0, -1, dtype=float)],
                         index=[d], columns=cols)     # S00 ranked highest
    ret, _ = run_backtest(score, prices, [d], cost_bps=0.0)
    assert abs(ret.sum()) < 1e-12, f"earned {ret.sum():.4f} from the signal day"


def test_backtest_earns_the_next_day_return():
    n_stocks, n_days = 20, 60
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    prices = pd.DataFrame(100.0, index=dates, columns=cols)
    d_pos = 30
    prices.iloc[d_pos + 1:, 0] = 110.0                # +10% the day AFTER
    d = dates[d_pos]
    score = pd.DataFrame([np.arange(n_stocks, 0, -1, dtype=float)],
                         index=[d], columns=cols)
    ret, _ = run_backtest(score, prices, [d], cost_bps=0.0)
    k = max(1, int(round(C.TOP_QUANTILE * n_stocks)))
    assert abs(ret.sum() - 0.10 / k) < 1e-12, ret.sum()


def test_mined_momentum_matches_curated_orientation():
    panel = generate_panel(n_stocks=40, n_days=500, seed=1)
    pos = grid_positions(panel["prices"], rebalance_grid(panel["prices"]))
    curated = build_curated_factors(panel, pos)
    mined = build_mining_candidates(panel, pos)
    # mom_120d uses lookback 120 / skip 20, identical to momentum_6_1
    pd.testing.assert_frame_equal(mined["mom_120d"], curated["momentum_6_1"])
    pd.testing.assert_frame_equal(mined["neg_mom_5d"], -mined["mom_5d"])


def test_non_point_in_time_panel_drops_fundamental_factors():
    panel = generate_panel(n_stocks=40, n_days=500, seed=1)
    panel["point_in_time_fundamentals"] = False
    pos = grid_positions(panel["prices"], rebalance_grid(panel["prices"]))
    curated = build_curated_factors(panel, pos)
    mined = build_mining_candidates(panel, pos)
    for name in ("log_market_cap", "earnings_yield", "turnover_20d"):
        assert name not in curated, name
    for name in ("log_mktcap", "ep"):
        assert name not in mined, name
    assert "momentum_12_1" in curated and "mom_120d" in mined


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("  ok -", name)
    print("All regression tests passed.")
