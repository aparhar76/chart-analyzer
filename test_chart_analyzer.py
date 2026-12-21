import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import chart_analyzer as ca


def test_no_lookahead_bias():
    """Appending future bars never changes idx or confirm_idx of prior pivots."""
    p = ca.Params()
    df_full = ca.demo_prices(seed=42, n=600)
    atr_full = ca.compute_atr(df_full, p.atr_n)
    (hi_full, hi_c_full), (lo_full, lo_c_full) = ca.find_pivots(df_full, atr_full, p)

    for cutoff in (200, 300, 450):
        df_sub = df_full.iloc[:cutoff]
        atr_sub = ca.compute_atr(df_sub, p.atr_n)
        (hi_sub, hi_c_sub), (lo_sub, lo_c_sub) = ca.find_pivots(df_sub, atr_sub, p)

        # In full run, keep only pivots confirmed strictly before cutoff
        hi_mask = hi_c_full < cutoff
        lo_mask = lo_c_full < cutoff

        np.testing.assert_array_equal(hi_sub, hi_full[hi_mask])
        np.testing.assert_array_equal(hi_c_sub, hi_c_full[hi_mask])
        np.testing.assert_array_equal(lo_sub, lo_full[lo_mask])
        np.testing.assert_array_equal(lo_c_sub, lo_c_full[lo_mask])

        # Every pivot must have confirm_idx > idx and confirm_idx < cutoff
        assert np.all(hi_c_sub > hi_sub)
        assert np.all(hi_c_sub < cutoff)
        assert np.all(lo_c_sub > lo_sub)
        assert np.all(lo_c_sub < cutoff)


def test_complete_linkage_bound():
    """Every cluster satisfies log(band_hi / band_lo) <= tol_log + 1e-9."""
    p = ca.Params()
    df = ca.demo_prices(seed=7, n=600)
    atr = ca.compute_atr(df, p.atr_n)
    (hi, _), (lo, _) = ca.find_pivots(df, atr, p)

    atr_pct = (atr / df["Close"]).replace([np.inf, -np.inf], np.nan).dropna()
    tol_log = float(p.cluster_atr * atr_pct.median())

    for mode in ("mixed", "split"):
        pm = ca.Params(level_mode=mode)
        levels = ca.cluster_levels(df, hi, lo, atr, pm)
        assert len(levels) > 0
        for _, row in levels.iterrows():
            width_log = np.log(row["band_hi"] / row["band_lo"])
            assert width_log <= tol_log + 1e-9

    # Adversarial chaining test: closely spaced chain exceeding tol_log end-to-end
    tol = 0.03
    chain_prices = [100.0 * np.exp(0.01 * k) for k in range(10)]
    pts = [(k, px, "H") for k, px in enumerate(chain_prices)]
    groups = ca._cluster(pts, tol_log=tol, min_touches=2)
    assert len(groups) >= 2
    for g in groups:
        ps = [q[1] for q in g]
        assert np.log(max(ps) / min(ps)) <= tol + 1e-9


def test_recency_weighted_level_center():
    """Exponential recency weighting shifts level center toward newer pivots."""
    df = ca.demo_prices(seed=1, n=300).copy()
    # Force two pivot highs at idx 50 (price 100.0) and idx 299 (price 102.0)
    df.iloc[50, df.columns.get_loc("High")] = 100.0
    df.iloc[299, df.columns.get_loc("High")] = 102.0
    atr = pd.Series(5.0, index=df.index)  # large ATR so tol_log easily groups both
    hi = np.array([50, 299])
    lo = np.array([], dtype=int)

    p_eq = ca.Params(cluster_atr=1.0, min_touches=2, recency_halflife=0, level_mode="mixed")
    lv_eq = ca.cluster_levels(df, hi, lo, atr, p_eq)
    assert np.isclose(lv_eq.iloc[0]["price"], 101.0)

    p_rw = ca.Params(cluster_atr=1.0, min_touches=2, recency_halflife=126, level_mode="mixed")
    lv_rw = ca.cluster_levels(df, hi, lo, atr, p_rw)
    assert lv_rw.iloc[0]["price"] > 101.5


def test_violation_metrics_and_clean_touch_ratio():
    """violation_count counts decisive band crosses after the first member pivot."""
    n = 80
    idx = pd.bdate_range("2025-01-01", periods=n)
    close = np.full(n, 105.0)
    # After first member pivot at bar 20, decisively cross down then back up
    close[30] = 95.0  # cross down: prev 105 > 101, curr 95 < 99 - 0.25*2
    close[31] = 95.0
    close[40] = 105.0  # cross up: prev 95 < 99, curr 105 > 101 + 0.25*2
    df = pd.DataFrame({
        "Open": close,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": np.full(n, 1e6),
    }, index=idx)
    atr = pd.Series(2.0, index=idx)
    levels = pd.DataFrame([{
        "price": 100.0, "band_lo": 99.0, "band_hi": 101.0,
        "touches": 2, "n_highs": 1, "n_lows": 1, "mix": "1L/1H",
        "role": "both", "last_idx": 50, "bars_since": 29,
        "members": [(20, 99.0, "L"), (50, 101.0, "H")],
    }], columns=ca.LEVEL_COLS)

    out_lv, _ = ca.add_strength(df, atr, levels, ca.Params())
    assert int(out_lv.loc[0, "violation_count"]) == 2
    assert np.isclose(out_lv.loc[0, "clean_touch_ratio"], 0.5)


def test_fit_trend_theilslopes_robust_to_outlier():
    """A single outlier pivot does not substantially skew Theil-Sen slope."""
    p = ca.Params(trend_lookback=200, n_pivots_trend=5, envelope=True)
    idx = np.array([10, 30, 50, 70, 90])
    prices = np.zeros(120)
    true_slope = 0.002
    prices[idx] = 100.0 * np.exp(true_slope * idx)
    prices[50] *= 1.35  # inject big outlier on the middle pivot

    line = ca.fit_trend(idx, prices, p, side="upper")
    assert line is not None
    assert abs(line["slope"] - true_slope) < 0.0005


def test_cli_smoke(tmp_path):
    """chart_analyzer.py --demo --no-chart runs cleanly and writes valid CSVs."""
    script = Path(__file__).parent / "chart_analyzer.py"
    out_dir = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(script), "--demo", "--no-chart", "--out", str(out_dir)],
        capture_output=True, text=True, check=True,
    )
    assert res.returncode == 0

    metrics_csv = out_dir / "chart_metrics.csv"
    levels_csv = out_dir / "levels.csv"
    members_csv = out_dir / "level_members.csv"
    assert metrics_csv.exists()
    assert levels_csv.exists()
    assert members_csv.exists()

    mdf = pd.read_csv(metrics_csv)
    assert len(mdf) == 1
    assert "vol_bucket" in mdf.columns
    assert mdf.loc[0, "vol_bucket"] in ("low", "mid", "high", "n/a")
    assert "support_violations" in mdf.columns
    assert "support_clean_touch_ratio" in mdf.columns
    assert "support_is_flipped" in mdf.columns
    assert "support_high_signal" in mdf.columns
    assert "support_rr_to_resist" in mdf.columns
    assert "support_crowded" in mdf.columns
    assert "resistance_violations" in mdf.columns
    assert "resistance_clean_touch_ratio" in mdf.columns
    assert "resistance_is_flipped" in mdf.columns
    assert "resistance_high_signal" in mdf.columns

    ldf = pd.read_csv(levels_csv)
    assert len(ldf) > 0
    assert "violation_count" in ldf.columns
    assert "clean_touch_ratio" in ldf.columns
    assert "is_flipped" in ldf.columns
    assert "high_signal" in ldf.columns
    assert np.all((ldf["clean_touch_ratio"] >= 0) & (ldf["clean_touch_ratio"] <= 1))

    memdf = pd.read_csv(members_csv)
    assert len(memdf) > 0


def test_vol_bucket_and_level_flags():
    """Verify vol_bucket, is_flipped, high_signal, support_rr_to_resist, and support_crowded."""
    # vol_bucket edge case: fewer than 60 valid bars -> 'n/a'
    df_short = ca.demo_prices(seed=5, n=50)
    atr_short = ca.compute_atr(df_short, 14)
    assert ca.compute_vol_bucket(df_short, atr_short) == "n/a"

    # Full analyze() returns valid new fields
    df = ca.demo_prices(seed=7, n=600)
    out = ca.analyze(df, ca.Params())
    m = out["metrics"]
    assert m["vol_bucket"] in ("low", "mid", "high")
    assert isinstance(m["support_is_flipped"], bool)
    assert isinstance(m["support_high_signal"], bool)
    assert isinstance(m["resistance_is_flipped"], bool)
    assert isinstance(m["resistance_high_signal"], bool)
    assert isinstance(m["support_crowded"], bool)

    lv = out["levels"]
    assert "is_flipped" in lv.columns and "high_signal" in lv.columns
    for _, row in lv.iterrows():
        expected_flip = bool(row["n_highs"] > 0 and row["n_lows"] > 0)
        assert bool(row["is_flipped"]) == expected_flip
        expected_hi = bool(
            row["touches"] >= 3
            and pd.notna(row["clean_touch_ratio"])
            and row["clean_touch_ratio"] >= 0.5
            and m["vol_bucket"] in ("low", "mid")
        )
        assert bool(row["high_signal"]) == expected_hi

    if pd.notna(m["support"]) and pd.notna(m["resistance"]):
        assert pd.notna(m["support_rr_to_resist"])
        assert m["support_crowded"] == bool(m["support_rr_to_resist"] < 1.5)
