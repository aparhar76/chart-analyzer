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
    """backtest_levels.ipynb parses cleanly as valid nbformat v4 JSON with 10 cells."""
    nb_path = Path(__file__).parent / "backtest_levels.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) == 10
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("code", "markdown")
        assert isinstance(cell["source"], list)
    c1_src = "".join(nb["cells"][0]["source"])
    assert "RUN_RANKING_STUDY" in c1_src


def test_multiprocessing_matches_single_thread():
    """run_backtest(n_jobs=-1) produces identical events and metrics to n_jobs=1."""
    data = {f"DEMO_{i}": ca.demo_prices(seed=i, n=550) for i in range(1, 5)}
    p = ca.Params()
    cfg = be.BacktestConfig(recluster_freq=15, lookback_bars=350, horizon_n=10)

    ev1 = be.run_backtest(data, p=p, cfg=cfg, n_jobs=1)
    evp = be.run_backtest(data, p=p, cfg=cfg, n_jobs=-1)

    assert len(ev1) == len(evp)
    pd.testing.assert_frame_equal(ev1, evp)


def test_filter_events_and_trade_realism():
    """filter_events, slippage_bps, max_open_positions, and confirm_close behave accurately."""
    data = {f"DEMO_{i}": ca.demo_prices(seed=i, n=650) for i in range(1, 4)}
    p = ca.Params()
    cfg_base = be.BacktestConfig(recluster_freq=15, lookback_bars=400, horizon_n=10)
    ev_df = be.run_backtest(data, p=p, cfg=cfg_base, n_jobs=1)
    assert not ev_df.empty

    flt = be.filter_events(ev_df, min_touches=3, min_clean_touch_ratio=0.5, vol_buckets=["low", "mid"])
    if not flt.empty:
        assert np.all(flt["touches"] >= 3)
        assert np.all(flt["clean_touch_ratio"] >= 0.5)
        assert set(flt["vol_bucket"].unique()).issubset({"low", "mid"})

    # Slippage reduces expectancy_r vs 0 bps
    _, st0, _ = be.simulate_trades(data, ev_df, cfg=be.BacktestConfig(slippage_bps=0.0, horizon_n=10))
    _, st10, _ = be.simulate_trades(data, ev_df, cfg=be.BacktestConfig(slippage_bps=10.0, horizon_n=10))
    assert st0["n_trades"] == st10["n_trades"]
    if st0["n_trades"] > 0:
        assert st10["expectancy_r"] < st0["expectancy_r"]

    # max_open_positions cap respected
    _, st_cap, _ = be.simulate_trades(
        data, ev_df, cfg=be.BacktestConfig(max_open_positions=2, horizon_n=10)
    )
    assert st_cap["max_concurrent_open"] <= 2

    # confirm_close mode runs cleanly
    _, st_conf, _ = be.simulate_trades(
        data, ev_df, cfg=be.BacktestConfig(entry_mode="confirm_close", horizon_n=10)
    )
    assert "n_trades" in st_conf


def test_export_report_bundle(tmp_path):
    """export_report_bundle writes .md report and .zip archive cleanly."""
    import zipfile

    data = {f"DEMO_{i}": ca.demo_prices(seed=i, n=550) for i in range(1, 3)}
    p = ca.Params()
    cfg = be.BacktestConfig(recluster_freq=20, lookback_bars=350, n_bootstrap=50, horizon_n=10)
    ev_df = be.run_backtest(data, p=p, cfg=cfg, n_jobs=1)
    summary_df = pd.DataFrame([be.block_bootstrap_lift_ci(ev_df, n_bootstrap=50)]).assign(period="ALL").set_index("period")
    _, spread_df = be.quintile_report(ev_df)
    slices = be.slice_breakdown(ev_df)
    _, ov, by_r = be.simulate_trades(data, ev_df, cfg=cfg)

    fake_png = tmp_path / "sample.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\n")

    md_path, zip_path = be.export_report_bundle(
        reports_dir=tmp_path / "reports",
        universe="demo",
        p=p,
        cfg=cfg,
        summary_df=summary_df,
        spread_df=spread_df,
        slices=slices,
        trade_unfiltered=(ov, by_r),
        trade_filtered=(ov, by_r),
        trade_strict=(ov, by_r),
        staleness_unfiltered=slices.get("staleness_bucket"),
        staleness_filtered=slices.get("staleness_bucket"),
        min_rr_sweep_df=be.sweep_min_rr(data, ev_df, cfg=cfg),
        structural_horizon_df=pd.DataFrame([{"horizon_n": 40, "target_strategy": "rank1_high", "n_trades": ov["n_trades"]}]),
        date_range="2025-01-01 to 2026-12-20",
        runtime_sec=1.2,
        chart_paths=[fake_png],
        timestamp="20261220_190000",
    )
    assert md_path.exists()
    assert zip_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. Run Metadata" in md_text
    assert "## 2. Event Study & Control Baseline" in md_text
    assert "## 6. OOS Trade-Rule Summary" in md_text
    assert "### Strict OOS" in md_text
    assert "## 7. Fresh vs. Stale & Crowding (`min_rr`) Sweep" in md_text
    assert "## 8. Longer-Horizon Structural Target Check" in md_text
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert md_path.name in names
        assert fake_png.name in names


def test_events_parquet_cache(tmp_path):
    """load_or_run_backtest caches Parquet and skips recomputation on second load."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("pyarrow not installed")

    data = {"DEMO_1": ca.demo_prices(seed=1, n=550)}
    p = ca.Params()
    cfg = be.BacktestConfig(recluster_freq=20, lookback_bars=350, horizon_n=10)

    ev1, path1, cached1 = be.load_or_run_backtest(data, tmp_path, "demo", p=p, cfg=cfg, n_jobs=1)
    assert not cached1
    assert path1.exists()

    ev2, path2, cached2 = be.load_or_run_backtest(data, tmp_path, "demo", p=p, cfg=cfg, n_jobs=1)
    assert cached2
    assert path1 == path2
    assert len(ev1) == len(ev2)


def test_staleness_bucket_and_slice():
    """staleness_bucket labels <=90 as fresh and >90 as stale, and appears in slice_breakdown."""
    data = {f"DEMO_{i}": ca.demo_prices(seed=i, n=700) for i in range(1, 4)}
    cfg = be.BacktestConfig(recluster_freq=15, lookback_bars=500, horizon_n=10)
    ev_df = be.run_backtest(data, p=ca.Params(), cfg=cfg, n_jobs=1)
    assert not ev_df.empty
    assert "bars_since" in ev_df.columns
    assert "staleness_bucket" in ev_df.columns
    assert np.all(ev_df.loc[ev_df["bars_since"] <= 90, "staleness_bucket"] == "fresh")
    assert np.all(ev_df.loc[ev_df["bars_since"] > 90, "staleness_bucket"] == "stale")

    slices = be.slice_breakdown(ev_df)
    assert "staleness_bucket" in slices
    assert "hold_lift" in slices["staleness_bucket"].columns


def test_min_rr_filter_and_rank1_high_mode():
    """min_rr skips crowded targets, allows Open Sky trades, and rank1_high uses Rank #1 target."""
    n = 80
    idx = pd.bdate_range("2025-01-01", periods=n)
    cl = np.full(n, 102.0)
    hi = np.full(n, 103.0)
    lo = np.full(n, 101.0)
    df = pd.DataFrame({"Open": cl, "High": hi, "Low": lo, "Close": cl, "Volume": np.full(n, 1e6)}, index=idx)
    data = {"SYN": df}

    # Support long: entry=100.5, stop=99.5 - 0.5*1.0 = 99.0 -> risk = 1.5
    # Event 0: crowded nearest_high target = 101.5 (R:R = 1.0/1.5 = 0.67 < 1.5),
    #          stale rank1_high target = 106.5 (R:R = 6.0/1.5 = 4.0)
    # Event 1: Open Sky (no opposing target) -> passes min_rr using target_r=2.0 fallback
    events = pd.DataFrame([
        {
            "ticker": "SYN", "bar_idx": 10, "date": idx[10], "side": "support",
            "ma_regime": "bull", "vol_bucket": "low", "touches": 3, "clean_touch_ratio": 0.8,
            "band_lo": 99.5, "band_hi": 100.5, "approach_close": 100.5, "atr": 1.0,
            "next_target": 101.5, "next_level_target": 101.5,
            "next_high_level_target": 101.5, "next_high_level_bars_since": 20.0,
            "rank1_high_res_price": 106.5, "rank1_high_res_bars_since": 120.0,
            "rank1_high_sup_band_lo": np.nan,
        },
        {
            "ticker": "SYN", "bar_idx": 30, "date": idx[30], "side": "support",
            "ma_regime": "bull", "vol_bucket": "low", "touches": 3, "clean_touch_ratio": 0.8,
            "band_lo": 99.5, "band_hi": 100.5, "approach_close": 100.5, "atr": 1.0,
            "next_target": np.nan, "next_level_target": np.nan,
            "next_high_level_target": np.nan, "next_high_level_bars_since": np.nan,
            "rank1_high_res_price": np.nan, "rank1_high_res_bars_since": np.nan,
            "rank1_high_sup_band_lo": np.nan,
        },
    ])
    cfg = be.BacktestConfig(entry_mode="touch_limit", use_next_level_target=True, target_r=2.0, horizon_n=10)

    # No min_rr: both trades taken
    tr_none, ov_none, _ = be.simulate_trades(data, events, cfg=cfg, min_rr=None, target_mode="nearest_high")
    assert ov_none["n_trades"] == 2
    assert np.isclose(tr_none.iloc[0]["target"], 101.5)
    assert np.isclose(tr_none.iloc[1]["target"], 100.5 + 2.0 * 1.5)

    # min_rr=1.5: crowded event 0 skipped, Open Sky event 1 allowed
    tr_15, ov_15, _ = be.simulate_trades(data, events, cfg=cfg, min_rr=1.5, target_mode="nearest_high")
    assert ov_15["n_trades"] == 1
    assert tr_15.iloc[0]["date"] == idx[30]

    # rank1_high (incl. stale): uses 106.5 for event 0
    tr_r1, _, _ = be.simulate_trades(
        data, events, cfg=cfg, min_rr=1.5, target_mode="rank1_high",
        exclude_stale_targets=False, horizon_n_override=40,
    )
    assert len(tr_r1) == 2
    assert np.isclose(tr_r1.iloc[0]["target"], 106.5)

    # rank1_high (fresh only): excludes stale 106.5 (bars_since=120 > 90) -> Open Sky fallback 2R
    tr_r1_fresh, _, _ = be.simulate_trades(
        data, events, cfg=cfg, target_mode="rank1_high", exclude_stale_targets=True,
    )
    assert np.isclose(tr_r1_fresh.iloc[0]["target"], 100.5 + 2.0 * 1.5)

    # sweep_min_rr returns expected comparison columns
    sw = be.sweep_min_rr(data, events, cfg=cfg, thresholds=(None, 1.0, 1.5, 2.0), target_mode="nearest_high")
    assert list(sw["n_trades"]) == [2, 1, 1, 1]
    for col in ("min_rr", "n_trades", "win_rate", "expectancy_r", "profit_factor", "max_drawdown_r", "total_r"):
        assert col in sw.columns


def test_cache_schema_validation(tmp_path):
    """load_or_run_backtest auto-recomputes when required columns are missing from Parquet cache."""
    data = {"DEMO_1": ca.demo_prices(seed=1, n=550)}
    p = ca.Params()
    cfg = be.BacktestConfig(recluster_freq=20, lookback_bars=350, horizon_n=10)
    cache_path = tmp_path / f"events_{be.events_cache_key('demo', p, cfg)}.parquet"

    # Write stale-schema Parquet missing REQUIRED_EVENT_COLS
    pd.DataFrame({"ticker": ["DEMO_1"], "date": [pd.Timestamp("2025-01-02")]}).to_parquet(cache_path, index=False)

    ev_df, out_path, from_cache = be.load_or_run_backtest(data, tmp_path, "demo", p=p, cfg=cfg, n_jobs=1)
    assert not from_cache
    assert out_path == cache_path
    for col in be.REQUIRED_EVENT_COLS:
        assert col in ev_df.columns
    assert be.events_cache_key("demo", p, cfg).endswith("_v2")


def test_analyze_band_strength_multivariate():
    """Multivariate L2 logit returns finite coefficients, z/p-values, and OOS comparison."""
    rng = np.random.default_rng(7)
    n_is, n_oos = 150, 150
    n = n_is + n_oos
    dates = list(pd.bdate_range("2022-01-03", periods=n_is)) + list(pd.bdate_range("2024-01-02", periods=n_oos))
    touches = rng.integers(2, 7, size=n)
    ctr = np.clip(rng.uniform(0.3, 1.0, size=n), 0.0, 1.0)
    is_flipped = rng.integers(0, 2, size=n).astype(bool)
    bars_since = rng.integers(1, 200, size=n)
    vol_bucket = rng.choice(["low", "mid", "high"], size=n)
    side = rng.choice(["support", "resistance"], size=n)
    logit = 0.5 * (touches - 4) + 2.0 * (ctr - 0.65) + 0.3 * is_flipped.astype(float) - 0.2 * np.log1p(bars_since)
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_hold = (rng.uniform(size=n) < prob).astype(int)
    ctrl_is_hold = rng.integers(0, 2, size=n)

    ev_df = pd.DataFrame({
        "date": dates,
        "touches": touches,
        "clean_touch_ratio": ctr,
        "is_flipped": is_flipped,
        "high_signal": (touches >= 3) & (ctr >= 0.5) & pd.Series(vol_bucket).isin(["low", "mid"]),
        "bars_since": bars_since,
        "vol_bucket": vol_bucket,
        "side": side,
        "is_hold": is_hold,
        "ctrl_is_hold": ctrl_is_hold,
    })

    feat_df, oos_df = be.analyze_band_strength_multivariate(ev_df, is_end_date="2023-12-31", l2_reg=1.0)
    assert not feat_df.empty
    assert not oos_df.empty
    assert set(feat_df["scope"].unique()) == {"all", "support", "resistance"}
    for col in ("coef", "odds_ratio", "se", "z_score", "p_value"):
        assert np.all(np.isfinite(feat_df[col].to_numpy(float)))
    assert set(oos_df["method"].unique()) == {"lexicographic_current", "linear_is_pooled", "linear_is_by_side"}
    assert set(oos_df["scope"].unique()) == {"all", "support", "resistance"}


def test_structural_stop_and_rank1_support_only():
    """stop_mode='rank1_high' widens stops and reduces initial_rr; rank1_support_only filters."""
    n = 100
    idx = pd.bdate_range("2025-01-01", periods=n)
    cl = np.full(n, 102.0)
    hi = np.full(n, 103.0)
    lo = np.full(n, 101.0)
    data = {"SYN": pd.DataFrame({"Open": cl, "High": hi, "Low": lo, "Close": cl, "Volume": np.full(n, 1e6)}, index=idx)}

    # Event 0: touched support [99.5, 100.5], deeper Rank #1 support band_lo = 96.5 -> NOT Rank #1 support
    # Event 1: touched support [99.5, 100.5], Rank #1 support band_lo = 99.5 -> IS Rank #1 support
    events = pd.DataFrame([
        {
            "ticker": "SYN", "bar_idx": 10, "date": idx[10], "side": "support",
            "ma_regime": "bull", "vol_bucket": "low", "touches": 3, "clean_touch_ratio": 0.8,
            "band_lo": 99.5, "band_hi": 100.5, "approach_close": 100.5, "atr": 1.0,
            "next_target": 106.5, "next_level_target": 106.5,
            "next_high_level_target": 106.5, "next_high_level_bars_since": 20.0,
            "rank1_high_res_price": 106.5, "rank1_high_res_bars_since": 20.0,
            "rank1_high_sup_band_lo": 96.5,
        },
        {
            "ticker": "SYN", "bar_idx": 30, "date": idx[30], "side": "support",
            "ma_regime": "bull", "vol_bucket": "low", "touches": 4, "clean_touch_ratio": 0.85,
            "band_lo": 99.5, "band_hi": 100.5, "approach_close": 100.5, "atr": 1.0,
            "next_target": 106.5, "next_level_target": 106.5,
            "next_high_level_target": 106.5, "next_high_level_bars_since": 20.0,
            "rank1_high_res_price": 106.5, "rank1_high_res_bars_since": 20.0,
            "rank1_high_sup_band_lo": 99.5,
        },
    ])
    cfg = be.BacktestConfig(entry_mode="touch_limit", use_next_level_target=True, break_m_atr=0.5, horizon_n=10)

    tr_near, _, _ = be.simulate_trades(data, events, cfg=cfg, target_mode="rank1_high", stop_mode="nearest")
    tr_r1s, _, _ = be.simulate_trades(data, events, cfg=cfg, target_mode="rank1_high", stop_mode="rank1_high")
    assert len(tr_near) == 2 and len(tr_r1s) == 2
    # Event 0 stop widens from 99.0 to 96.0, cutting initial_rr from 6.0/1.5=4.0 to 6.0/4.5=1.333
    assert np.isclose(tr_near.iloc[0]["stop"], 99.0)
    assert np.isclose(tr_r1s.iloc[0]["stop"], 96.0)
    assert tr_r1s.iloc[0]["initial_rr"] < tr_near.iloc[0]["initial_rr"]

    # rank1_support_only=True skips Event 0, keeps Event 1
    tr_only, ov_only, _ = be.simulate_trades(
        data, events, cfg=cfg, target_mode="rank1_high", stop_mode="rank1_high", rank1_support_only=True
    )
    assert ov_only["n_trades"] == 1
    assert tr_only.iloc[0]["date"] == idx[30]

    # compare_support_stop_variants returns all 3 variants x 2 horizons
    cmp_df = be.compare_support_stop_variants(data, events, cfg=cfg, horizons=(40, 60))
    assert len(cmp_df) == 6
    assert set(cmp_df["variant"].unique()) == {
        "nearest_floor_baseline", "nearest_entry_rank1_stop", "rank1_support_only"
    }
    for col in ("horizon_n", "variant", "n_trades", "avg_initial_rr", "win_rate",
                "expectancy_r", "profit_factor", "max_drawdown_r", "total_r", "max_concurrent_open"):
        assert col in cmp_df.columns


def test_export_report_bundle_ranking_sections_optional(tmp_path):
    """export_report_bundle includes Sections 9 & 10 when provided and omits when None."""
    p = ca.Params()
    cfg = be.BacktestConfig()
    empty = pd.DataFrame()
    md_omit, _ = be.export_report_bundle(
        reports_dir=tmp_path / "omit", universe="demo", p=p, cfg=cfg,
        summary_df=empty, spread_df=empty, slices={}, timestamp="20261221_000001",
    )
    txt_omit = md_omit.read_text(encoding="utf-8")
    assert "## 9. Band-Ranking & Feature Importance" not in txt_omit
    assert "## 10. Nearest vs. Rank #1 Support" not in txt_omit
    assert "## 9. Bundled Charts" in txt_omit

    df_feat = pd.DataFrame([{"scope": "all", "feature": "touches", "coef": 0.4}])
    df_oos = pd.DataFrame([{"scope": "all", "method": "linear_is_pooled", "q5_minus_q1_lift": 0.08}])
    df_stop = pd.DataFrame([{"horizon_n": 40, "variant": "nearest_floor_baseline", "n_trades": 10}])
    md_inc, _ = be.export_report_bundle(
        reports_dir=tmp_path / "inc", universe="demo", p=p, cfg=cfg,
        summary_df=empty, spread_df=empty, slices={},
        ranking_feature_df=df_feat, ranking_oos_compare_df=df_oos, support_stop_compare_df=df_stop,
        timestamp="20261221_000002",
    )
    txt_inc = md_inc.read_text(encoding="utf-8")
    assert "## 9. Band-Ranking & Feature Importance (IS -> OOS)" in txt_inc
    assert "## 10. Nearest vs. Rank #1 Support & Structural Stop (OOS)" in txt_inc
    assert "## 11. Bundled Charts" in txt_inc
