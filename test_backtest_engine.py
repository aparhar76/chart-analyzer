import json
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_engine as be
import chart_analyzer as ca


def test_pit_levels_no_future_confirm():
    """Levels at rebalance date t never include any pivot with confirm_idx > t."""
    p = ca.Params()
    cfg = be.BacktestConfig(recluster_freq=5, lookback_bars=250)
    df = ca.demo_prices(seed=11, n=450)

    rebal_levels, atr, _, _ = be.generate_pit_levels(df, p=p, cfg=cfg)
    assert len(rebal_levels) > 0

    for t, levels in rebal_levels.items():
        for lv in levels:
            assert lv["max_confirm_idx"] <= t
            # All member indices must lie within the rolling lookback window
            win_start = max(0, t - cfg.lookback_bars + 1)
            for g_idx, _, _ in lv["members"]:
                assert win_start <= g_idx <= t


def test_cooldown_enforcement():
    """Repeated touches of the same band within cooldown_bars produce only one event."""
    n = 260
    idx = pd.bdate_range("2024-01-01", periods=n)
    # Build mostly flat price around 105 with a synthetic support band [99.5, 100.5]
    close = np.full(n, 105.0)
    high = np.full(n, 106.0)
    low = np.full(n, 104.0)

    # Trigger 3 touches within 10 bars: bars 210, 213, 216
    for b in (210, 213, 216):
        low[b] = 100.2
    # Trigger a 4th touch after cooldown (>= 10 bars after 210)
    low[225] = 100.2

    df = pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": np.full(n, 1e6)},
        index=idx,
    )
    rebal = {
        205: [{
            "rebalance_idx": 205, "price": 100.0, "band_lo": 99.5, "band_hi": 100.5,
            "touches": 2, "n_highs": 0, "n_lows": 2, "mix": "2L/0H", "role": "both",
            "last_idx": 180, "bars_since": 25, "vol_share_pct": 5.0, "vol_per_atr_pct": 2.0,
            "avg_rel_vol": 1.1, "avg_reaction_atr": 2.0, "violation_count": 0,
            "clean_touch_ratio": 1.0, "members": [(150, 99.5, "L"), (180, 100.5, "L")],
            "max_confirm_idx": 185,
        }]
    }
    cfg = be.BacktestConfig(approach_atr=0.35, cooldown_bars=10, horizon_n=10)
    ev_df, _ = be.run_ticker_events("SYN", df, p=ca.Params(), cfg=cfg, rebalance_levels=rebal)

    assert len(ev_df) == 2
    assert list(ev_df["bar_idx"]) == [210, 225]
    assert list(ev_df["touch_number"]) == [1, 2]


def test_daily_bar_ambiguity_records_break():
    """When both hold and break trigger on the same bar, outcome must be 'break'."""
    cfg = be.BacktestConfig(bounce_k_atr=1.5, break_m_atr=0.5, horizon_n=5)
    # Support bar at b=0, ATR=2.0, band=[99, 101], entry_ref=101
    # break_lvl = 99 - 1.0 = 98.0; hold_lvl = 101 + 3.0 = 104.0
    # Bar 1 spikes high to 105 (hold) AND closes at 97 (break)
    hi = np.array([102.0, 105.0, 101.0, 101.0])
    lo = np.array([99.5, 96.5, 99.0, 99.0])
    cl = np.array([101.5, 97.0, 100.0, 100.0])

    oc, bars, mfe, mae = be.evaluate_outcome("support", 99.0, 101.0, 101.0, 2.0, 0, hi, lo, cl, cfg)
    assert oc == "break"
    assert bars == 1
    assert np.isfinite(mfe) and np.isfinite(mae)

    # Mirror for resistance: band=[99, 101], entry_ref=99
    # break_lvl = 101 + 1.0 = 102.0; hold_lvl = 99 - 3.0 = 96.0
    hi_r = np.array([100.5, 104.0, 100.0, 100.0])
    lo_r = np.array([98.5, 95.0, 99.0, 99.0])
    cl_r = np.array([98.5, 103.0, 100.0, 100.0])

    oc_r, bars_r, _, _ = be.evaluate_outcome("resistance", 99.0, 101.0, 99.0, 2.0, 0, hi_r, lo_r, cl_r, cfg)
    assert oc_r == "break"
    assert bars_r == 1


def test_end_to_end_synthetic_smoke():
    """Full event study, bootstrap CI, quintiles, slices, and trade overlay run offline."""
    data = {f"DEMO_{i}": ca.demo_prices(seed=i, n=700) for i in range(1, 5)}
    p = ca.Params()
    cfg = be.BacktestConfig(recluster_freq=10, lookback_bars=400, n_bootstrap=100, horizon_n=10)

    ev_df = be.run_backtest(data, p=p, cfg=cfg)
    assert not ev_df.empty
    assert "ctrl_is_hold" in ev_df.columns
    assert "is_flipped" in ev_df.columns
    assert "touch_number" in ev_df.columns
    assert np.all(ev_df["max_confirm_idx"] < ev_df["bar_idx"])

    ci = be.block_bootstrap_lift_ci(ev_df, n_bootstrap=cfg.n_bootstrap, seed=42)
    assert ci["n_events"] > 0
    assert ci["ci_lo"] <= ci["ci_hi"]

    q_tables, spread_df = be.quintile_report(ev_df)
    assert len(q_tables) > 0
    assert "q5_minus_q1_lift" in spread_df.columns

    slices = be.slice_breakdown(ev_df)
    assert "ma_regime" in slices
    assert "is_flipped" in slices

    trades, overall, by_regime = be.simulate_trades(data, ev_df, cfg=cfg)
    assert "n_trades" in overall
    assert "expectancy_r" in overall
    assert "max_drawdown_r" in overall
    assert isinstance(by_regime, pd.DataFrame)


def test_notebook_valid_nbformat_v4():
    """backtest_levels.ipynb parses cleanly as valid nbformat v4 JSON with 6 cells."""
    nb_path = Path(__file__).parent / "backtest_levels.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) == 6
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("code", "markdown")
        assert isinstance(cell["source"], list)
