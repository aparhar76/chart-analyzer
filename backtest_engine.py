#!/usr/bin/env python3
"""
backtest_engine.py - point-in-time backtesting framework for chart_analyzer.py.

Evaluates support/resistance levels produced by chart_analyzer.py without
lookahead bias using:
  1. Weekly rolling re-clustering of strictly confirmed causal pivots.
  2. Approach-event study with hold/break/unresolved outcomes and daily-bar
     ambiguity resolution (break/stop hits first).
  3. Regime- and volatility-matched control baseline on non-level dates.
  4. Two-way block bootstrap (calendar_week x ticker) 95% confidence intervals.
  5. Strength metric quintile validation and slice breakdowns.
  6. Walk-forward parameter sensitivity grid search (IS vs. OOS) with plateau
     selection.
  7. Simple trade-rule overlay reporting Expectancy (R), Win Rate, Profit
     Factor, Max Drawdown (R), and Trade Count.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, spearmanr

from chart_analyzer import (
    Params,
    add_strength,
    cluster_levels,
    compute_atr,
    find_pivots,
)


# ----------------------------------------------------------------- config
@dataclass
class BacktestConfig:
    recluster_freq: int = 5            # re-cluster confirmed pivots every N trading days
    lookback_bars: int = 504           # rolling 2-year window for clustering & strength
    approach_atr: float = 0.35         # distance from band edge to trigger an approach event
    bounce_k_atr: float = 1.5          # reversal distance in ATRs to count as a hold
    break_m_atr: float = 0.5           # close beyond opposite band edge in ATRs = break
    horizon_n: int = 10                # forward evaluation window in bars
    cooldown_bars: int = 10            # min bars between events on the same level band
    is_end_date: str = "2023-12-31"    # In-Sample cutoff; Out-of-Sample starts next day
    n_bootstrap: int = 1000            # block-bootstrap iterations for 95% CIs
    grid_recluster_freq: int = 10      # coarser rebalance step for IS grid search
    entry_mode: str = "touch_limit"    # 'touch_limit' ('limit') or 'confirm_close' ('confirm')
    target_r: float = 2.0              # fixed R-multiple target for trade overlay
    use_next_level_target: bool = True # use nearest opposing level target when available
    include_shorts: bool = False       # trade overlay: long support (+ optional short resistance)
    slippage_bps: float = 0.0          # round-trip slippage in basis points of entry price
    max_open_positions: Optional[int] = None  # optional cap on concurrent open trades
    control_clearance_atr: float = 1.5 # control bar clearance from any active level, in ATRs
    vol_window: int = 252              # causal rolling window for volatility tertile bucket
    random_seed: int = 42


# ---------------------------------------------------------- indicators/state
def compute_regime_and_vol(
    df: pd.DataFrame,
    atr: pd.Series,
    vol_window: int = 252,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal MA regime and rolling ATR/Close tertile bucket."""
    close = df["Close"].astype(float)
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    regime = np.full(len(df), "n/a", dtype=object)
    valid = sma200.notna().to_numpy()
    c = close.to_numpy()
    s50 = sma50.to_numpy()
    s200 = sma200.to_numpy()
    regime[valid] = "mixed"
    regime[valid & (c > s50) & (s50 > s200)] = "bull"
    regime[valid & (c < s50) & (s50 < s200)] = "bear"

    vol_pct = (atr / close).replace([np.inf, -np.inf], np.nan)
    pct_rank = vol_pct.rolling(vol_window, min_periods=min(60, vol_window)).rank(pct=True)
    vol_bucket = np.full(len(df), "n/a", dtype=object)
    pr = pct_rank.to_numpy()
    v_ok = np.isfinite(pr)
    vol_bucket[v_ok & (pr <= 1.0 / 3.0)] = "low"
    vol_bucket[v_ok & (pr > 1.0 / 3.0) & (pr <= 2.0 / 3.0)] = "mid"
    vol_bucket[v_ok & (pr > 2.0 / 3.0)] = "high"

    return regime, vol_bucket


# ------------------------------------------------- point-in-time level gen
def _level_records_from_df(
    levels: pd.DataFrame,
    win_start: int,
    rebalance_idx: int,
    hi_confirm_map: Dict[int, int],
    lo_confirm_map: Dict[int, int],
) -> List[dict]:
    """Convert clustered levels DataFrame into lightweight dicts with global indices."""
    recs = []
    if levels.empty:
        return recs
    for _, lv in levels.iterrows():
        members_global = []
        max_confirm = -1
        for idx_w, px, kind in lv["members"]:
            g_idx = int(idx_w) + win_start
            members_global.append((g_idx, float(px), kind))
            c_idx = hi_confirm_map.get(g_idx, -1) if kind == "H" else lo_confirm_map.get(g_idx, -1)
            if c_idx > max_confirm:
                max_confirm = c_idx
        recs.append({
            "rebalance_idx": rebalance_idx,
            "price": float(lv["price"]),
            "band_lo": float(lv["band_lo"]),
            "band_hi": float(lv["band_hi"]),
            "touches": int(lv["touches"]),
            "n_highs": int(lv["n_highs"]),
            "n_lows": int(lv["n_lows"]),
            "mix": str(lv["mix"]),
            "role": str(lv["role"]),
            "last_idx": int(lv["last_idx"]) + win_start,
            "bars_since": int(lv["bars_since"]),
            "vol_share_pct": float(lv["vol_share_pct"]) if pd.notna(lv["vol_share_pct"]) else np.nan,
            "vol_per_atr_pct": float(lv["vol_per_atr_pct"]) if pd.notna(lv["vol_per_atr_pct"]) else np.nan,
            "avg_rel_vol": float(lv["avg_rel_vol"]) if pd.notna(lv["avg_rel_vol"]) else np.nan,
            "avg_reaction_atr": float(lv["avg_reaction_atr"]) if pd.notna(lv["avg_reaction_atr"]) else np.nan,
            "violation_count": int(lv["violation_count"]) if pd.notna(lv["violation_count"]) else 0,
            "clean_touch_ratio": float(lv["clean_touch_ratio"]) if pd.notna(lv["clean_touch_ratio"]) else np.nan,
            "is_flipped": bool(lv["is_flipped"]) if "is_flipped" in lv and pd.notna(lv["is_flipped"]) else bool(lv["n_highs"] > 0 and lv["n_lows"] > 0),
            "high_signal": bool(lv["high_signal"]) if "high_signal" in lv and pd.notna(lv["high_signal"]) else False,
            "members": members_global,
            "max_confirm_idx": max_confirm,
        })
    return recs


def generate_pit_levels(
    df: pd.DataFrame,
    p: Params = Params(),
    cfg: BacktestConfig = BacktestConfig(),
) -> Tuple[Dict[int, List[dict]], pd.Series, np.ndarray, np.ndarray]:
    """Generate point-in-time active levels at each rebalance date.

    Returns:
        (rebalance_levels, atr, ma_regime, vol_bucket)
        where `rebalance_levels[t]` is the list of level dicts computed using
        only pivots with `confirm_idx <= t` inside `[max(0, t - lookback_bars + 1), t]`.
    """
    atr = compute_atr(df, p.atr_n)
    ma_regime, vol_bucket = compute_regime_and_vol(df, atr, vol_window=cfg.vol_window)
    (hi_idx, hi_confirm), (lo_idx, lo_confirm) = find_pivots(df, atr, p)

    hi_confirm_map = {int(i): int(c) for i, c in zip(hi_idx, hi_confirm)}
    lo_confirm_map = {int(i): int(c) for i, c in zip(lo_idx, lo_confirm)}

    n = len(df)
    start = max(200, p.atr_n * 4)
    rebalance_levels: Dict[int, List[dict]] = {}

    if n <= start:
        return rebalance_levels, atr, ma_regime, vol_bucket

    for t in range(start, n, max(1, cfg.recluster_freq)):
        win_start = max(0, t - cfg.lookback_bars + 1)
        hi_t = hi_idx[(hi_confirm <= t) & (hi_idx >= win_start)]
        lo_t = lo_idx[(lo_confirm <= t) & (lo_idx >= win_start)]

        df_win = df.iloc[win_start: t + 1]
        atr_win = atr.iloc[win_start: t + 1]
        levels = cluster_levels(df_win, hi_t - win_start, lo_t - win_start, atr_win, p)
        levels, _ = add_strength(df_win, atr_win, levels, p, vol_bucket=str(vol_bucket[t]))
        rebalance_levels[t] = _level_records_from_df(
            levels, win_start, t, hi_confirm_map, lo_confirm_map
        )

    return rebalance_levels, atr, ma_regime, vol_bucket


# --------------------------------------------------------- outcome evaluation
def evaluate_outcome(
    side: str,
    band_lo: float,
    band_hi: float,
    entry_ref: float,
    atr_b: float,
    b: int,
    hi_arr: np.ndarray,
    lo_arr: np.ndarray,
    close_arr: np.ndarray,
    cfg: BacktestConfig,
) -> Tuple[str, int, float, float]:
    """Evaluate hold / break / unresolved outcome and MFE/MAE over horizon_n.

    Daily-bar ambiguity rule: if both break and hold trigger on the same bar,
    `break` is recorded first.
    """
    n = len(close_arr)
    end = min(b + 1 + cfg.horizon_n, n)
    if end <= b + 1 or not np.isfinite(atr_b) or atr_b <= 0:
        return "unresolved", 0, np.nan, np.nan

    f_hi = hi_arr[b + 1: end]
    f_lo = lo_arr[b + 1: end]
    f_cl = close_arr[b + 1: end]

    if side == "support":
        break_lvl = band_lo - cfg.break_m_atr * atr_b
        hold_lvl = entry_ref + cfg.bounce_k_atr * atr_b
        mfe_atr = float((f_hi.max() - entry_ref) / atr_b)
        mae_atr = float((entry_ref - f_lo.min()) / atr_b)
        for offset in range(len(f_cl)):
            hit_break = f_cl[offset] <= break_lvl
            hit_hold = f_hi[offset] >= hold_lvl
            if hit_break:
                return "break", offset + 1, mfe_atr, mae_atr
            if hit_hold:
                return "hold", offset + 1, mfe_atr, mae_atr
    else:  # resistance
        break_lvl = band_hi + cfg.break_m_atr * atr_b
        hold_lvl = entry_ref - cfg.bounce_k_atr * atr_b
        mfe_atr = float((entry_ref - f_lo.min()) / atr_b)
        mae_atr = float((f_hi.max() - entry_ref) / atr_b)
        for offset in range(len(f_cl)):
            hit_break = f_cl[offset] >= break_lvl
            hit_hold = f_lo[offset] <= hold_lvl
            if hit_break:
                return "break", offset + 1, mfe_atr, mae_atr
            if hit_hold:
                return "hold", offset + 1, mfe_atr, mae_atr

    return "unresolved", len(f_cl), mfe_atr, mae_atr


def _bands_overlap(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
    return (lo1 <= hi2) and (hi1 >= lo2)


# ----------------------------------------------------------- event study run
def _calendar_week_key(ts: pd.Timestamp) -> str:
    iso = ts.isocalendar()
    return f"{int(iso.year)}-W{int(iso.week):02d}"


def run_ticker_events(
    ticker: str,
    df: pd.DataFrame,
    p: Params = Params(),
    cfg: BacktestConfig = BacktestConfig(),
    rebalance_levels: Optional[Dict[int, List[dict]]] = None,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Scan a single ticker for approach events and collect non-level control bars."""
    if len(df) < max(200, p.atr_n * 4) + cfg.horizon_n + 2:
        return pd.DataFrame(), []

    if rebalance_levels is None:
        rebalance_levels, atr, ma_regime, vol_bucket = generate_pit_levels(df, p, cfg)
    else:
        atr = compute_atr(df, p.atr_n)
        ma_regime, vol_bucket = compute_regime_and_vol(df, atr, vol_window=cfg.vol_window)

    if not rebalance_levels:
        return pd.DataFrame(), []

    rebal_dates = sorted(rebalance_levels.keys())
    hi_arr = df["High"].to_numpy(float)
    lo_arr = df["Low"].to_numpy(float)
    cl_arr = df["Close"].to_numpy(float)
    atr_arr = atr.to_numpy(float)
    dates = df.index
    n = len(df)

    # Active cooldown & touch tracking per side: list of [last_bar, lo, hi, count]
    band_state: Dict[str, List[list]] = {"support": [], "resistance": []}
    events: List[dict] = []
    control_pool: List[dict] = []

    r_ptr = 0
    active_levels: List[dict] = rebalance_levels[rebal_dates[0]]
    first_bar = rebal_dates[0] + 1
    last_bar = n - 1 - cfg.horizon_n

    for b in range(first_bar, last_bar + 1):
        # Advance rebalance pointer strictly BEFORE bar b (only levels from t < b)
        while r_ptr + 1 < len(rebal_dates) and rebal_dates[r_ptr + 1] < b:
            r_ptr += 1
            active_levels = rebalance_levels[rebal_dates[r_ptr]]

        a_b = atr_arr[b]
        if not np.isfinite(a_b) or a_b <= 0:
            continue

        c_prev = cl_arr[b - 1]
        c_curr = cl_arr[b]
        h_curr = hi_arr[b]
        l_curr = lo_arr[b]
        wk = _calendar_week_key(dates[b])
        reg = str(ma_regime[b])
        vb = str(vol_bucket[b])

        # Check control eligibility (no active level within +/- control_clearance_atr * ATR)
        if active_levels:
            min_dist = min(abs(lv["price"] - c_curr) for lv in active_levels)
            is_clear = min_dist > cfg.control_clearance_atr * a_b
        else:
            is_clear = True

        if is_clear and reg != "n/a" and vb != "n/a":
            control_pool.append({
                "ticker": ticker,
                "bar_idx": b,
                "date": dates[b],
                "calendar_week": wk,
                "ma_regime": reg,
                "vol_bucket": vb,
                "atr": a_b,
                "high": h_curr,
                "low": l_curr,
                "close": c_curr,
            })

        # Scan active levels for approach events
        for lv in active_levels:
            b_lo = lv["band_lo"]
            b_hi = lv["band_hi"]
            role = lv["role"]

            sides_triggered = []
            if role != "resistance" and c_prev > b_hi and l_curr <= b_hi + cfg.approach_atr * a_b:
                sides_triggered.append("support")
            if role != "support" and c_prev < b_lo and h_curr >= b_lo - cfg.approach_atr * a_b:
                sides_triggered.append("resistance")

            for side in sides_triggered:
                # Cooldown & touch_number tracking keyed by side + overlapping band
                matched = None
                for st in band_state[side]:
                    if _bands_overlap(b_lo, b_hi, st[1], st[2]):
                        matched = st
                        break
                if matched is not None:
                    if (b - matched[0]) < cfg.cooldown_bars:
                        continue
                    matched[0] = b
                    matched[1] = min(matched[1], b_lo)
                    matched[2] = max(matched[2], b_hi)
                    matched[3] += 1
                    touch_num = matched[3]
                else:
                    band_state[side].append([b, b_lo, b_hi, 1])
                    touch_num = 1

                entry_ref = b_hi if side == "support" else b_lo
                outcome, bars_to_out, mfe_atr, mae_atr = evaluate_outcome(
                    side, b_lo, b_hi, entry_ref, a_b, b, hi_arr, lo_arr, cl_arr, cfg
                )
                is_flipped = (lv["n_highs"] > 0) if side == "support" else (lv["n_lows"] > 0)

                # Nearest opposing level (raw & high_signal) and Rank #1 high_signal levels
                def _rank_key(o: dict):
                    ctr = float(o["clean_touch_ratio"]) if np.isfinite(o["clean_touch_ratio"]) else -1.0
                    return (-int(o["touches"]), -ctr, -int(bool(o["is_flipped"])), int(o["bars_since"]))

                if side == "support":
                    opps = [o["band_lo"] for o in active_levels if o["band_lo"] > entry_ref]
                    next_target = min(opps) if opps else np.nan
                    high_opps = [
                        o for o in active_levels
                        if o.get("high_signal") and o["band_lo"] > entry_ref
                    ]
                    if high_opps:
                        nh = min(high_opps, key=lambda o: o["band_lo"])
                        next_high_target = float(nh["band_lo"])
                        next_high_bars_since = float(nh["bars_since"])
                    else:
                        next_high_target = np.nan
                        next_high_bars_since = np.nan
                else:
                    opps = [o["band_hi"] for o in active_levels if o["band_hi"] < entry_ref]
                    next_target = max(opps) if opps else np.nan
                    high_opps = [
                        o for o in active_levels
                        if o.get("high_signal") and o["band_hi"] < entry_ref
                    ]
                    if high_opps:
                        nh = max(high_opps, key=lambda o: o["band_hi"])
                        next_high_target = float(nh["band_hi"])
                        next_high_bars_since = float(nh["bars_since"])
                    else:
                        next_high_target = np.nan
                        next_high_bars_since = np.nan

                high_res_above = [
                    o for o in active_levels
                    if o.get("high_signal") and o["role"] != "support" and o["price"] > entry_ref
                ]
                if high_res_above:
                    r1_res = min(high_res_above, key=_rank_key)
                    rank1_high_res_price = float(r1_res["price"])
                    rank1_high_res_bars_since = float(r1_res["bars_since"])
                else:
                    rank1_high_res_price = np.nan
                    rank1_high_res_bars_since = np.nan

                high_sup_below = [
                    o for o in active_levels
                    if o.get("high_signal") and o["role"] != "resistance" and o["price"] < entry_ref
                ]
                if high_sup_below:
                    r1_sup = min(high_sup_below, key=_rank_key)
                    rank1_high_sup_band_lo = float(r1_sup["band_lo"])
                else:
                    rank1_high_sup_band_lo = np.nan

                bars_since_val = int(lv["bars_since"])
                staleness_bucket = "fresh" if bars_since_val <= 90 else "stale"

                events.append({
                    "ticker": ticker,
                    "bar_idx": b,
                    "date": dates[b],
                    "calendar_week": wk,
                    "side": side,
                    "level_mode": p.level_mode,
                    "rebalance_idx": lv["rebalance_idx"],
                    "max_confirm_idx": lv["max_confirm_idx"],
                    "price": lv["price"],
                    "band_lo": b_lo,
                    "band_hi": b_hi,
                    "band_width_atr": (b_hi - b_lo) / a_b,
                    "entry_ref": entry_ref,
                    "approach_close": c_curr,
                    "atr": a_b,
                    "next_target": next_target,
                    "next_level_target": next_target,
                    "next_high_level_target": next_high_target,
                    "next_high_level_bars_since": next_high_bars_since,
                    "rank1_high_res_price": rank1_high_res_price,
                    "rank1_high_res_bars_since": rank1_high_res_bars_since,
                    "rank1_high_sup_band_lo": rank1_high_sup_band_lo,
                    "outcome": outcome,
                    "is_hold": int(outcome == "hold"),
                    "is_break": int(outcome == "break"),
                    "bars_to_outcome": bars_to_out,
                    "mfe_atr": mfe_atr,
                    "mae_atr": mae_atr,
                    "touches": lv["touches"],
                    "n_highs": lv["n_highs"],
                    "n_lows": lv["n_lows"],
                    "mix": lv["mix"],
                    "is_flipped": bool(is_flipped),
                    "high_signal": bool(lv.get("high_signal", False)),
                    "touch_number": touch_num,
                    "touch_bucket": "3+" if touch_num >= 3 else str(touch_num),
                    "vol_share_pct": lv["vol_share_pct"],
                    "vol_per_atr_pct": lv["vol_per_atr_pct"],
                    "avg_rel_vol": lv["avg_rel_vol"],
                    "avg_reaction_atr": lv["avg_reaction_atr"],
                    "violation_count": lv["violation_count"],
                    "clean_touch_ratio": lv["clean_touch_ratio"],
                    "bars_since": bars_since_val,
                    "staleness_bucket": staleness_bucket,
                    "ma_regime": reg,
                    "vol_bucket": vb,
                })

    return pd.DataFrame(events), control_pool


# --------------------------------------------------- control baseline match
def match_controls(
    events_df: pd.DataFrame,
    control_pool: List[dict],
    data_dict: Dict[str, pd.DataFrame],
    cfg: BacktestConfig = BacktestConfig(),
) -> pd.DataFrame:
    """Match each real event to a non-level control bar with identical regime & vol bucket.

    Preference order:
      1. Same (ma_regime, vol_bucket, calendar_week)
      2. Same (ma_regime, vol_bucket, ticker)
      3. Same (ma_regime, vol_bucket)
      4. Fallback: any eligible control bar
    """
    if events_df.empty:
        return events_df.copy()

    rng = np.random.default_rng(cfg.random_seed)
    out = events_df.copy()

    if not control_pool:
        for col in ("ctrl_outcome", "ctrl_is_hold", "ctrl_mfe_atr", "ctrl_mae_atr", "ctrl_ticker", "ctrl_date"):
            out[col] = np.nan
        return out

    # Pre-index price arrays for fast evaluation
    arrays = {
        t: (df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float))
        for t, df in data_dict.items()
    }

    by_rv_wk: Dict[Tuple[str, str, str], List[dict]] = {}
    by_rv_tk: Dict[Tuple[str, str, str], List[dict]] = {}
    by_rv: Dict[Tuple[str, str], List[dict]] = {}
    for rec in control_pool:
        r, v = rec["ma_regime"], rec["vol_bucket"]
        by_rv_wk.setdefault((r, v, rec["calendar_week"]), []).append(rec)
        by_rv_tk.setdefault((r, v, rec["ticker"]), []).append(rec)
        by_rv.setdefault((r, v), []).append(rec)

    c_outcomes, c_holds, c_mfes, c_maes, c_tickers, c_dates = [], [], [], [], [], []
    for _, ev in out.iterrows():
        key_rv = (ev["ma_regime"], ev["vol_bucket"])
        cands = (
            by_rv_wk.get((*key_rv, ev["calendar_week"]))
            or by_rv_tk.get((*key_rv, ev["ticker"]))
            or by_rv.get(key_rv)
            or control_pool
        )
        pick = cands[int(rng.integers(0, len(cands)))]
        hi_arr, lo_arr, cl_arr = arrays[pick["ticker"]]
        a_c = pick["atr"]
        width = max(0.0, float(ev["band_width_atr"])) * a_c
        side = ev["side"]
        if side == "support":
            syn_lo = pick["low"]
            syn_hi = syn_lo + width
            entry_ref = syn_hi
        else:
            syn_hi = pick["high"]
            syn_lo = syn_hi - width
            entry_ref = syn_lo

        oc, _, mfe, mae = evaluate_outcome(
            side, syn_lo, syn_hi, entry_ref, a_c, pick["bar_idx"], hi_arr, lo_arr, cl_arr, cfg
        )
        c_outcomes.append(oc)
        c_holds.append(int(oc == "hold"))
        c_mfes.append(mfe)
        c_maes.append(mae)
        c_tickers.append(pick["ticker"])
        c_dates.append(pick["date"])

    out["ctrl_outcome"] = c_outcomes
    out["ctrl_is_hold"] = c_holds
    out["ctrl_mfe_atr"] = c_mfes
    out["ctrl_mae_atr"] = c_maes
    out["ctrl_ticker"] = c_tickers
    out["ctrl_date"] = c_dates
    return out


# ------------------------------------------------------- full backtest run
def _run_ticker_worker(args: Tuple[str, pd.DataFrame, Params, BacktestConfig]):
    ticker, df, p, cfg = args
    return run_ticker_events(ticker, df, p=p, cfg=cfg)


def _resolve_n_jobs(n_jobs: int) -> int:
    if n_jobs is None or n_jobs == 1:
        return 1
    if n_jobs <= 0:
        return max(1, os.cpu_count() or 1)
    return n_jobs


def run_backtest(
    data_dict: Dict[str, pd.DataFrame],
    p: Params = Params(),
    cfg: BacktestConfig = BacktestConfig(),
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    n_jobs: int = -1,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Run point-in-time event study and control matching across a universe of tickers.

    `n_jobs=-1` uses all available CPU cores via `ProcessPoolExecutor`.
    `n_jobs=1` runs sequentially in-process for deterministic debugging/tests.
    Results are assembled in input ticker order so `n_jobs=-1` matches `n_jobs=1`.
    """
    items = list(data_dict.items())
    workers = _resolve_n_jobs(n_jobs)
    tasks = [(t, df, p, cfg) for t, df in items]

    if workers == 1 or len(tasks) <= 1:
        it: Iterable = tasks
        if show_progress:
            try:
                from tqdm.auto import tqdm
                it = tqdm(tasks, desc=f"p_atr={p.pivot_atr} c_atr={p.cluster_atr} {p.level_mode}")
            except ImportError:
                pass
        results = [_run_ticker_worker(t) for t in it]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(_run_ticker_worker, tasks)
            if show_progress:
                try:
                    from tqdm.auto import tqdm
                    it = tqdm(it, total=len(tasks),
                              desc=f"p_atr={p.pivot_atr} c_atr={p.cluster_atr} {p.level_mode}")
                except ImportError:
                    pass
            results = list(it)

    frames: List[pd.DataFrame] = []
    ctrl_pool: List[dict] = []
    for ev_df, cpool in results:
        if not ev_df.empty:
            frames.append(ev_df)
        ctrl_pool.extend(cpool)

    if not frames:
        return pd.DataFrame()

    events_df = pd.concat(frames, ignore_index=True)
    if date_start is not None:
        events_df = events_df[events_df["date"] >= pd.Timestamp(date_start)]
    if date_end is not None:
        events_df = events_df[events_df["date"] <= pd.Timestamp(date_end)]
    if events_df.empty:
        return events_df

    # Keep control pool in same date slice when provided
    if date_start is not None:
        ts_start = pd.Timestamp(date_start)
        ctrl_pool = [r for r in ctrl_pool if r["date"] >= ts_start]
    if date_end is not None:
        ts_end = pd.Timestamp(date_end)
        ctrl_pool = [r for r in ctrl_pool if r["date"] <= ts_end]

    return match_controls(events_df.reset_index(drop=True), ctrl_pool, data_dict, cfg=cfg)


REQUIRED_EVENT_COLS = (
    "staleness_bucket",
    "next_level_target",
    "next_high_level_target",
    "rank1_high_res_price",
    "rank1_high_sup_band_lo",
)


def events_cache_key(universe: str, p: Params, cfg: BacktestConfig) -> str:
    """Deterministic cache key for Parquet persistence of event-study outputs."""
    return f"{universe}_pa{p.pivot_atr}_ca{p.cluster_atr}_{p.level_mode}_rf{cfg.recluster_freq}_v2"


def load_or_run_backtest(
    data_dict: Dict[str, pd.DataFrame],
    cache_dir: Path | str,
    universe: str,
    p: Params = Params(),
    cfg: BacktestConfig = BacktestConfig(),
    refresh: bool = False,
    n_jobs: int = -1,
    show_progress: bool = False,
) -> Tuple[pd.DataFrame, Path, bool]:
    """Load cached events Parquet if present and schema-valid; otherwise run and save it.

    Returns `(events_df, cache_path, loaded_from_cache)`.
    """
    cache_path = Path(cache_dir) / f"events_{events_cache_key(universe, p, cfg)}.parquet"
    if cache_path.exists() and not refresh:
        cached = pd.read_parquet(cache_path)
        if cached.empty or all(col in cached.columns for col in REQUIRED_EVENT_COLS):
            return cached, cache_path, True
    ev_df = run_backtest(data_dict, p=p, cfg=cfg, n_jobs=n_jobs, show_progress=show_progress)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ev_df.to_parquet(cache_path, index=False)
    return ev_df, cache_path, False


def filter_events(
    events_df: pd.DataFrame,
    min_touches: Optional[int] = None,
    min_clean_touch_ratio: Optional[float] = None,
    vol_buckets: Optional[Sequence[str]] = None,
    sides: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Filter event-study rows by validated high-signal quality attributes."""
    if events_df.empty:
        return events_df.copy()
    mask = np.ones(len(events_df), dtype=bool)
    if min_touches is not None and "touches" in events_df.columns:
        mask &= events_df["touches"].to_numpy(float) >= min_touches
    if min_clean_touch_ratio is not None and "clean_touch_ratio" in events_df.columns:
        mask &= events_df["clean_touch_ratio"].to_numpy(float) >= min_clean_touch_ratio
    if vol_buckets is not None and "vol_bucket" in events_df.columns:
        mask &= events_df["vol_bucket"].isin(list(vol_buckets)).to_numpy()
    if sides is not None and "side" in events_df.columns:
        mask &= events_df["side"].isin(list(sides)).to_numpy()
    return events_df.loc[mask].reset_index(drop=True)


# ----------------------------------------------------------- statistics
def block_bootstrap_lift_ci(
    events_df: pd.DataFrame,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-way block bootstrap (calendar_week x ticker) 95% CI for Hold Rate Lift."""
    if events_df.empty or "ctrl_is_hold" not in events_df.columns:
        return {
            "n_events": 0,
            "hold_rate": np.nan,
            "ctrl_hold_rate": np.nan,
            "hold_lift": np.nan,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "mfe_atr": np.nan,
            "ctrl_mfe_atr": np.nan,
            "mfe_lift": np.nan,
            "mae_atr": np.nan,
            "ctrl_mae_atr": np.nan,
            "mae_lift": np.nan,
        }

    diff = (events_df["is_hold"].to_numpy(float) - events_df["ctrl_is_hold"].to_numpy(float))
    valid = np.isfinite(diff)
    if not valid.any():
        return {"n_events": 0, "hold_rate": np.nan, "ctrl_hold_rate": np.nan, "hold_lift": np.nan,
                "ci_lo": np.nan, "ci_hi": np.nan, "mfe_atr": np.nan, "ctrl_mfe_atr": np.nan,
                "mfe_lift": np.nan, "mae_atr": np.nan, "ctrl_mae_atr": np.nan, "mae_lift": np.nan}

    sub = events_df.loc[valid]
    d = diff[valid]
    _, w_ids = np.unique(sub["calendar_week"].to_numpy(), return_inverse=True)
    _, t_ids = np.unique(sub["ticker"].to_numpy(), return_inverse=True)
    n_w = int(w_ids.max()) + 1
    n_t = int(t_ids.max()) + 1

    rng = np.random.default_rng(seed)
    boots = np.empty(n_bootstrap, dtype=float)
    for k in range(n_bootstrap):
        w_cnt = np.bincount(rng.integers(0, n_w, size=n_w), minlength=n_w)
        t_cnt = np.bincount(rng.integers(0, n_t, size=n_t), minlength=n_t)
        wts = w_cnt[w_ids] * t_cnt[t_ids]
        ws = wts.sum()
        boots[k] = float(np.dot(wts, d) / ws) if ws > 0 else float(d.mean())

    lo_q = float(np.quantile(boots, alpha / 2.0))
    hi_q = float(np.quantile(boots, 1.0 - alpha / 2.0))

    hold_rate = float(sub["is_hold"].mean())
    ctrl_hold_rate = float(sub["ctrl_is_hold"].mean())
    mfe = float(sub["mfe_atr"].mean())
    cmfe = float(sub["ctrl_mfe_atr"].mean())
    mae = float(sub["mae_atr"].mean())
    cmae = float(sub["ctrl_mae_atr"].mean())

    return {
        "n_events": int(len(sub)),
        "hold_rate": hold_rate,
        "ctrl_hold_rate": ctrl_hold_rate,
        "hold_lift": hold_rate - ctrl_hold_rate,
        "ci_lo": lo_q,
        "ci_hi": hi_q,
        "mfe_atr": mfe,
        "ctrl_mfe_atr": cmfe,
        "mfe_lift": mfe - cmfe,
        "mae_atr": mae,
        "ctrl_mae_atr": cmae,
        "mae_lift": mae - cmae,
    }


# ------------------------------------------------------- analysis modules
DEFAULT_STRENGTH_METRICS = [
    "vol_per_atr_pct",
    "avg_rel_vol",
    "avg_reaction_atr",
    "clean_touch_ratio",
    "touches",
]


def quintile_report(
    events_df: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Group events into quintiles by strength metrics and compute Q5-Q1 spreads."""
    metrics = list(metrics or DEFAULT_STRENGTH_METRICS)
    tables: Dict[str, pd.DataFrame] = {}
    spread_rows: List[dict] = []

    if events_df.empty:
        return tables, pd.DataFrame()

    for m in metrics:
        if m not in events_df.columns:
            continue
        sub = events_df.dropna(subset=[m]).copy()
        if len(sub) < 5:
            continue
        ranked = sub[m].rank(method="first")
        sub["quintile"] = pd.qcut(ranked, q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
        grp = sub.groupby("quintile", observed=False).agg(
            n_events=("is_hold", "count"),
            metric_mean=(m, "mean"),
            hold_rate=("is_hold", "mean"),
            ctrl_hold_rate=("ctrl_is_hold", "mean"),
            mfe_atr=("mfe_atr", "mean"),
            mae_atr=("mae_atr", "mean"),
        )
        grp["hold_lift"] = grp["hold_rate"] - grp["ctrl_hold_rate"]
        tables[m] = grp

        lifts = grp["hold_lift"].to_numpy(float)
        rho, pval = spearmanr(np.arange(1, 6), lifts) if np.isfinite(lifts).all() else (np.nan, np.nan)
        spread_rows.append({
            "metric": m,
            "q1_lift": float(grp.loc["Q1", "hold_lift"]),
            "q5_lift": float(grp.loc["Q5", "hold_lift"]),
            "q5_minus_q1_lift": float(grp.loc["Q5", "hold_lift"] - grp.loc["Q1", "hold_lift"]),
            "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
            "spearman_p": float(pval) if np.isfinite(pval) else np.nan,
            "monotonic_inc": bool(np.all(np.diff(lifts) >= 0)),
        })

    return tables, pd.DataFrame(spread_rows)


def slice_breakdown(
    events_df: pd.DataFrame,
    by_cols: Optional[Sequence[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Slice hold rate, control hold rate, lift, and MFE/MAE across event attributes."""
    by_cols = list(
        by_cols
        or ["ma_regime", "level_mode", "is_flipped", "touch_bucket", "vol_bucket", "side", "staleness_bucket"]
    )
    out: Dict[str, pd.DataFrame] = {}
    if events_df.empty:
        return out
    for col in by_cols:
        if col not in events_df.columns:
            continue
        grp = events_df.groupby(col, observed=False).agg(
            n_events=("is_hold", "count"),
            hold_rate=("is_hold", "mean"),
            ctrl_hold_rate=("ctrl_is_hold", "mean"),
            mfe_atr=("mfe_atr", "mean"),
            mae_atr=("mae_atr", "mean"),
        )
        grp["hold_lift"] = grp["hold_rate"] - grp["ctrl_hold_rate"]
        out[col] = grp
    return out


# -------------------------------------------- walk-forward parameter grid
def run_param_grid(
    data_dict: Dict[str, pd.DataFrame],
    base_params: Params = Params(),
    cfg: BacktestConfig = BacktestConfig(),
    pivot_atrs: Sequence[float] = (1.0, 1.5, 2.0, 2.5),
    cluster_atrs: Sequence[float] = (0.5, 0.75, 1.0),
    level_modes: Sequence[str] = ("mixed",),
    date_end: Optional[str] = None,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Run coarse parameter sensitivity grid (defaults to In-Sample <= is_end_date).

    Uses `cfg.grid_recluster_freq` for faster sweeps while keeping weekly
    re-clustering for the main baseline and locked OOS evaluation.
    """
    cutoff = date_end if date_end is not None else cfg.is_end_date
    grid_cfg = replace(cfg, recluster_freq=cfg.grid_recluster_freq)
    rows = []
    for lm in level_modes:
        for pa in pivot_atrs:
            for ca in cluster_atrs:
                p = replace(base_params, pivot_atr=pa, cluster_atr=ca, level_mode=lm)
                ev = run_backtest(data_dict, p=p, cfg=grid_cfg, date_end=cutoff, n_jobs=n_jobs)
                if ev.empty:
                    rows.append({
                        "level_mode": lm, "pivot_atr": pa, "cluster_atr": ca,
                        "n_events": 0, "hold_rate": np.nan,
                        "ctrl_hold_rate": np.nan, "hold_lift": np.nan,
                    })
                else:
                    hr = float(ev["is_hold"].mean())
                    chr_ = float(ev["ctrl_is_hold"].mean())
                    rows.append({
                        "level_mode": lm, "pivot_atr": pa, "cluster_atr": ca,
                        "n_events": int(len(ev)), "hold_rate": hr,
                        "ctrl_hold_rate": chr_, "hold_lift": hr - chr_,
                    })
    return pd.DataFrame(rows)


def pick_plateau_params(grid_df: pd.DataFrame, min_events: int = 10) -> dict:
    """Select parameter combo with the highest neighbor-averaged Hold Rate Lift."""
    if grid_df.empty:
        return {}
    valid = grid_df[grid_df["n_events"] >= min_events].dropna(subset=["hold_lift"]).copy()
    if valid.empty:
        valid = grid_df.dropna(subset=["hold_lift"]).copy()
    if valid.empty:
        return {}

    scores = []
    for _, row in valid.iterrows():
        same_mode = valid[valid["level_mode"] == row["level_mode"]]
        pa_vals = sorted(same_mode["pivot_atr"].unique())
        ca_vals = sorted(same_mode["cluster_atr"].unique())
        pi = pa_vals.index(row["pivot_atr"])
        ci = ca_vals.index(row["cluster_atr"])
        nb_pa = pa_vals[max(0, pi - 1): min(len(pa_vals), pi + 2)]
        nb_ca = ca_vals[max(0, ci - 1): min(len(ca_vals), ci + 2)]
        nb = same_mode[same_mode["pivot_atr"].isin(nb_pa) & same_mode["cluster_atr"].isin(nb_ca)]
        scores.append(float(nb["hold_lift"].mean()))

    valid["plateau_score"] = scores
    best = valid.sort_values(["plateau_score", "hold_lift"], ascending=False).iloc[0]
    return {
        "level_mode": str(best["level_mode"]),
        "pivot_atr": float(best["pivot_atr"]),
        "cluster_atr": float(best["cluster_atr"]),
        "is_hold_lift": float(best["hold_lift"]),
        "plateau_score": float(best["plateau_score"]),
        "is_n_events": int(best["n_events"]),
    }


# ------------------------------------------------------- trade-rule overlay
def _compute_trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {
            "n_trades": 0, "avg_initial_rr": np.nan, "win_rate": np.nan, "expectancy_r": np.nan,
            "profit_factor": np.nan, "max_drawdown_r": np.nan, "total_r": 0.0,
            "max_concurrent_open": 0,
        }
    r = trades["pnl_r"].to_numpy(float)
    wins = r[r > 0]
    losses = r[r < 0]
    pf = float(wins.sum() / abs(losses.sum())) if losses.size and abs(losses.sum()) > 0 else np.inf
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    max_dd = float(np.max(peak - eq)) if len(eq) else 0.0
    max_conc = int(trades["concurrent_open"].max()) if "concurrent_open" in trades.columns else 0
    avg_rr = float(trades["initial_rr"].mean()) if "initial_rr" in trades.columns and trades["initial_rr"].notna().any() else np.nan
    return {
        "n_trades": int(len(r)),
        "avg_initial_rr": avg_rr,
        "win_rate": float((r > 0).mean()),
        "expectancy_r": float(r.mean()),
        "profit_factor": pf,
        "max_drawdown_r": max_dd,
        "total_r": float(r.sum()),
        "max_concurrent_open": max_conc,
    }


def _resolve_opposing_target(
    ev: pd.Series,
    side: str,
    target_mode: str,
    exclude_stale_targets: bool,
) -> float:
    """Resolve candidate opposing target price for the requested target_mode."""
    if target_mode == "nearest_raw":
        raw = ev.get("next_level_target", ev.get("next_target", np.nan))
        return float(raw) if pd.notna(raw) else np.nan
    if target_mode == "nearest_high":
        raw = ev.get("next_high_level_target", np.nan)
        bs = ev.get("next_high_level_bars_since", np.nan)
        if exclude_stale_targets and pd.notna(bs) and float(bs) > 90:
            return np.nan
        return float(raw) if pd.notna(raw) else np.nan
    if target_mode == "rank1_high":
        if side == "support":
            raw = ev.get("rank1_high_res_price", np.nan)
            bs = ev.get("rank1_high_res_bars_since", np.nan)
            if exclude_stale_targets and pd.notna(bs) and float(bs) > 90:
                return np.nan
            return float(raw) if pd.notna(raw) else np.nan
        raw = ev.get("rank1_high_sup_band_lo", np.nan)
        return float(raw) if pd.notna(raw) else np.nan
    raise ValueError(f"Unknown target_mode={target_mode!r}")


def simulate_trades(
    data_dict: Dict[str, pd.DataFrame],
    events_df: pd.DataFrame,
    cfg: BacktestConfig = BacktestConfig(),
    min_touches: Optional[int] = None,
    min_clean_touch_ratio: Optional[float] = None,
    vol_buckets: Optional[Sequence[str]] = None,
    sides: Optional[Sequence[str]] = None,
    min_rr: Optional[float] = None,
    target_mode: str = "nearest_high",
    exclude_stale_targets: bool = False,
    horizon_n_override: Optional[int] = None,
    stop_mode: str = "nearest",
    rank1_support_only: bool = False,
) -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Simulate simple trade-rule overlay on event study rows.

    Long near support (and optional short near resistance when `cfg.include_shorts`).
    Supports:
      - `entry_mode`: `'touch_limit'`/`'limit'` or `'confirm_close'`/`'confirm'`
        (enters on approach close only if close holds inside/beyond the band).
      - `target_mode`: `'nearest_raw'`, `'nearest_high'` (default), or `'rank1_high'`.
      - `stop_mode`: `'nearest'` (default: `band_lo - break_m_atr * atr`) or `'rank1_high'`
        (on support longs, anchors stop to `min(band_lo, rank1_high_sup_band_lo)`).
      - `rank1_support_only`: when True, skips support longs unless the touched band is
        the Rank #1 support (or no Rank #1 support exists).
      - `min_rr`: when set, skips trades whose opposing-target R:R is below `min_rr`
        (unobstructed "Open Sky" trades without an opposing target pass using `target_r`).
      - `exclude_stale_targets`: when True, treats stale opposing targets (`bars_since > 90`)
        as Open Sky (uses `target_r` fallback).
      - `horizon_n_override`: optional holding-window override (e.g. 40 or 60 bars).
      - `slippage_bps`: round-trip slippage in basis points deducted from P&L.
      - `max_open_positions`: caps simultaneous open trades; peak concurrency is
        always reported as `max_concurrent_open`.
      - Daily-bar ambiguity rule: stop assumed hit first.
    """
    filtered = filter_events(
        events_df,
        min_touches=min_touches,
        min_clean_touch_ratio=min_clean_touch_ratio,
        vol_buckets=vol_buckets,
        sides=sides,
    )
    if filtered.empty:
        return pd.DataFrame(), _compute_trade_stats(pd.DataFrame()), pd.DataFrame()

    arrays = {
        t: (df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float), df.index)
        for t, df in data_dict.items()
    }
    entry_mode = cfg.entry_mode
    is_confirm = entry_mode in ("confirm_close", "confirm")
    horizon_n = cfg.horizon_n if horizon_n_override is None else int(horizon_n_override)

    rows = []
    open_exits: List[pd.Timestamp] = []  # exit timestamps of currently open trades
    ev_sorted = filtered.sort_values("date")
    for _, ev in ev_sorted.iterrows():
        side = ev["side"]
        if side == "resistance" and not cfg.include_shorts:
            continue
        hi_arr, lo_arr, cl_arr, d_idx = arrays[ev["ticker"]]
        b = int(ev["bar_idx"])
        entry_date = pd.Timestamp(ev["date"])
        a_b = float(ev["atr"])
        if not np.isfinite(a_b) or a_b <= 0:
            continue

        # Prune closed positions strictly before current entry date
        open_exits = [dt for dt in open_exits if dt > entry_date]
        if cfg.max_open_positions is not None and len(open_exits) >= cfg.max_open_positions:
            continue

        approach_close = float(ev["approach_close"])
        if side == "support":
            if rank1_support_only:
                r1_sup = ev.get("rank1_high_sup_band_lo", np.nan)
                if pd.notna(r1_sup) and not np.isclose(float(ev["band_lo"]), float(r1_sup), rtol=0.0, atol=1e-4):
                    continue
            if is_confirm and approach_close < float(ev["band_lo"]):
                continue
            entry = approach_close if is_confirm else float(ev["band_hi"])
            stop_anchor = float(ev["band_lo"])
            if stop_mode == "rank1_high":
                r1_sup = ev.get("rank1_high_sup_band_lo", np.nan)
                if pd.notna(r1_sup) and float(r1_sup) < entry:
                    stop_anchor = min(stop_anchor, float(r1_sup))
            stop = stop_anchor - cfg.break_m_atr * a_b
            risk = entry - stop
            if risk <= 0:
                continue
            target = entry + cfg.target_r * risk
            if cfg.use_next_level_target:
                nt = _resolve_opposing_target(ev, side, target_mode, exclude_stale_targets)
                if np.isfinite(nt) and nt > entry:
                    target = nt
                    if min_rr is not None and (target - entry) / risk < min_rr:
                        continue
            direction = 1.0
        else:
            if is_confirm and approach_close > float(ev["band_hi"]):
                continue
            entry = approach_close if is_confirm else float(ev["band_lo"])
            stop = float(ev["band_hi"]) + cfg.break_m_atr * a_b
            risk = stop - entry
            if risk <= 0:
                continue
            target = entry - cfg.target_r * risk
            if cfg.use_next_level_target:
                nt = _resolve_opposing_target(ev, side, target_mode, exclude_stale_targets)
                if np.isfinite(nt) and nt < entry:
                    target = nt
                    if min_rr is not None and (entry - target) / risk < min_rr:
                        continue
            direction = -1.0

        end = min(b + 1 + horizon_n, len(cl_arr))
        if end <= b + 1:
            continue

        exit_idx = end - 1
        exit_px = float(cl_arr[exit_idx])
        exit_reason = "time"
        bars_held = exit_idx - b
        for f in range(b + 1, end):
            if direction > 0:
                hit_stop = lo_arr[f] <= stop
                hit_tgt = hi_arr[f] >= target
            else:
                hit_stop = hi_arr[f] >= stop
                hit_tgt = lo_arr[f] <= target
            if hit_stop:  # ambiguity rule: stop assumed hit first
                exit_px = stop
                exit_reason = "stop"
                exit_idx = f
                bars_held = f - b
                break
            if hit_tgt:
                exit_px = target
                exit_reason = "target"
                exit_idx = f
                bars_held = f - b
                break

        exit_date = pd.Timestamp(d_idx[exit_idx])
        open_exits.append(exit_date)
        concurrent_open = len(open_exits)

        slip_cost = entry * (cfg.slippage_bps / 10000.0) if cfg.slippage_bps else 0.0
        initial_rr = direction * (target - entry) / risk
        pnl_r = (direction * (exit_px - entry) - slip_cost) / risk
        rows.append({
            "ticker": ev["ticker"],
            "date": entry_date,
            "exit_date": exit_date,
            "side": side,
            "ma_regime": ev["ma_regime"],
            "entry": entry,
            "stop": stop,
            "target": target,
            "initial_rr": initial_rr,
            "exit_px": exit_px,
            "exit_reason": exit_reason,
            "bars_held": bars_held,
            "concurrent_open": concurrent_open,
            "pnl_r": pnl_r,
        })

    trades = pd.DataFrame(rows)
    overall = _compute_trade_stats(trades)
    if trades.empty:
        return trades, overall, pd.DataFrame()

    trades["cum_r"] = trades["pnl_r"].cumsum()
    regime_rows = []
    for reg, grp in trades.groupby("ma_regime"):
        st = _compute_trade_stats(grp)
        st["ma_regime"] = reg
        regime_rows.append(st)
    by_regime = pd.DataFrame(regime_rows).set_index("ma_regime")
    return trades, overall, by_regime


def sweep_min_rr(
    data_dict: Dict[str, pd.DataFrame],
    events_df: pd.DataFrame,
    cfg: BacktestConfig = BacktestConfig(),
    thresholds: Sequence[Optional[float]] = (None, 1.0, 1.5, 2.0),
    target_mode: str = "nearest_high",
    min_touches: Optional[int] = None,
    min_clean_touch_ratio: Optional[float] = None,
    vol_buckets: Optional[Sequence[str]] = None,
    sides: Optional[Sequence[str]] = None,
    exclude_stale_targets: bool = False,
    horizon_n_override: Optional[int] = None,
) -> pd.DataFrame:
    """Compare trade-rule performance across a sweep of `min_rr` crowding thresholds."""
    rows = []
    for thr in thresholds:
        _, ov, _ = simulate_trades(
            data_dict,
            events_df,
            cfg=cfg,
            min_touches=min_touches,
            min_clean_touch_ratio=min_clean_touch_ratio,
            vol_buckets=vol_buckets,
            sides=sides,
            min_rr=thr,
            target_mode=target_mode,
            exclude_stale_targets=exclude_stale_targets,
            horizon_n_override=horizon_n_override,
        )
        rows.append({
            "min_rr": "none" if thr is None else float(thr),
            "n_trades": ov["n_trades"],
            "win_rate": ov["win_rate"],
            "expectancy_r": ov["expectancy_r"],
            "profit_factor": ov["profit_factor"],
            "max_drawdown_r": ov["max_drawdown_r"],
            "total_r": ov["total_r"],
            "max_concurrent_open": ov["max_concurrent_open"],
        })
    return pd.DataFrame(rows)


# --------------------------------------- band-ranking & support/stop study
def _build_ranking_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build numeric feature matrix for multivariate band-strength analysis."""
    out = pd.DataFrame(index=df.index)
    out["touches"] = df["touches"].astype(float)
    out["clean_touch_ratio"] = df["clean_touch_ratio"].astype(float)
    out["is_flipped"] = df["is_flipped"].astype(float) if "is_flipped" in df.columns else 0.0
    bs = np.clip(df["bars_since"].to_numpy(float), 0.0, None)
    out["log_bars_since"] = np.log1p(bs)
    out["is_low_mid_vol"] = df["vol_bucket"].isin(["low", "mid"]).astype(float)
    out["is_resistance"] = (df["side"] == "resistance").astype(float)
    return out


def _fit_l2_logit(
    X_std: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic regression (intercept unregularized) via SciPy.

    Returns `(params, se, z_score, p_value)` where `params[0]` is the intercept.
    """
    n, k = X_std.shape
    X_aug = np.column_stack([np.ones(n, dtype=float), X_std])
    reg_vec = np.r_[0.0, np.full(k, float(l2_reg))]

    def loss_and_grad(theta: np.ndarray):
        z = X_aug @ theta
        p = expit(z)
        # Numerically stable log-loss: log(1 + exp(z)) - y*z
        nll = np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(reg_vec * theta * theta)
        grad = X_aug.T @ (p - y) + reg_vec * theta
        return float(nll), grad

    res = minimize(loss_and_grad, np.zeros(k + 1, dtype=float), jac=True, method="L-BFGS-B")
    theta = res.x
    p = expit(X_aug @ theta)
    w = p * (1.0 - p)
    H = (X_aug.T * w) @ X_aug + np.diag(reg_vec)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    z_score = theta / se
    p_value = 2.0 * norm.sf(np.abs(z_score))
    return theta, se, z_score, p_value


def _quintile_spread_for_score(sub: pd.DataFrame, score: np.ndarray) -> dict:
    if len(sub) < 5 or np.nanstd(score) == 0:
        return {
            "n_oos": int(len(sub)),
            "q1_lift": np.nan,
            "q5_lift": np.nan,
            "q5_minus_q1_lift": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
        }
    tmp = pd.DataFrame({
        "score": np.asarray(score, dtype=float),
        "is_hold": sub["is_hold"].to_numpy(float),
        "ctrl_is_hold": sub["ctrl_is_hold"].to_numpy(float),
    })
    ranked = tmp["score"].rank(method="first")
    tmp["quintile"] = pd.qcut(ranked, q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    grp = tmp.groupby("quintile", observed=False).agg(
        hold_rate=("is_hold", "mean"),
        ctrl_hold_rate=("ctrl_is_hold", "mean"),
    )
    grp["hold_lift"] = grp["hold_rate"] - grp["ctrl_hold_rate"]
    lifts = grp["hold_lift"].to_numpy(float)
    rho, pval = spearmanr(np.arange(1, 6), lifts) if np.isfinite(lifts).all() else (np.nan, np.nan)
    return {
        "n_oos": int(len(sub)),
        "q1_lift": float(grp.loc["Q1", "hold_lift"]),
        "q5_lift": float(grp.loc["Q5", "hold_lift"]),
        "q5_minus_q1_lift": float(grp.loc["Q5", "hold_lift"] - grp.loc["Q1", "hold_lift"]),
        "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
        "spearman_p": float(pval) if np.isfinite(pval) else np.nan,
    }


def _lexicographic_score(df: pd.DataFrame) -> np.ndarray:
    """Current stack-ranking percentile score based on existing priority tuple."""
    hi = (
        df["high_signal"].astype(float).to_numpy()
        if "high_signal" in df.columns
        else ((df["touches"] >= 3) & (df["clean_touch_ratio"] >= 0.5) & df["vol_bucket"].isin(["low", "mid"])).astype(float).to_numpy()
    )
    t = df["touches"].to_numpy(float)
    ctr = np.nan_to_num(df["clean_touch_ratio"].to_numpy(float), nan=-1.0)
    fl = df["is_flipped"].astype(float).to_numpy() if "is_flipped" in df.columns else np.zeros(len(df))
    neg_bs = -np.nan_to_num(df["bars_since"].to_numpy(float), nan=1e9)
    keys = np.column_stack([hi, t, ctr, fl, neg_bs])
    # Convert tuple ordering to normalized [0, 1] rank score
    order = np.lexsort((keys[:, 4], keys[:, 3], keys[:, 2], keys[:, 1], keys[:, 0]))
    ranks = np.empty(len(df), dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(df)) if len(df) > 1 else np.array([0.5])
    return ranks


def analyze_band_strength_multivariate(
    events_df: pd.DataFrame,
    is_end_date: str = "2023-12-31",
    l2_reg: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit L2 logistic band-strength models In-Sample and compare rankings Out-of-Sample.

    Returns:
        `(ranking_feature_df, ranking_oos_compare_df)`
    """
    if events_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    req = ["touches", "clean_touch_ratio", "bars_since", "vol_bucket", "side", "is_hold", "ctrl_is_hold", "date"]
    work = events_df.dropna(subset=[c for c in req if c in events_df.columns]).copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()

    cutoff = pd.Timestamp(is_end_date)
    is_df = work[pd.to_datetime(work["date"]) <= cutoff].copy()
    oos_df = work[pd.to_datetime(work["date"]) > cutoff].copy()

    # Graceful fallback if synthetic data has no split around cutoff
    if len(is_df) < 20 or len(oos_df) < 20:
        return pd.DataFrame(), pd.DataFrame()

    feats_all = _build_ranking_features(work)
    feat_names_pooled = ["touches", "clean_touch_ratio", "is_flipped", "log_bars_since", "is_low_mid_vol", "is_resistance"]
    feat_names_side = ["touches", "clean_touch_ratio", "is_flipped", "log_bars_since", "is_low_mid_vol"]

    feat_rows = []
    fitted_models = {}

    for scope, mask_fn, fnames in [
        ("all", lambda d: np.ones(len(d), dtype=bool), feat_names_pooled),
        ("support", lambda d: (d["side"] == "support").to_numpy(), feat_names_side),
        ("resistance", lambda d: (d["side"] == "resistance").to_numpy(), feat_names_side),
    ]:
        sub_is = is_df.loc[mask_fn(is_df)]
        if len(sub_is) < 10:
            continue
        X_raw = feats_all.loc[sub_is.index, fnames].to_numpy(float)
        y = sub_is["is_hold"].to_numpy(float)
        mu = X_raw.mean(axis=0)
        sd = X_raw.std(axis=0)
        sd_safe = np.where(sd > 0, sd, 1.0)
        X_std = (X_raw - mu) / sd_safe

        theta, se, z_score, p_value = _fit_l2_logit(X_std, y, l2_reg=l2_reg)
        fitted_models[scope] = (fnames, mu, sd_safe, theta)
        for j, fname in enumerate(fnames, start=1):
            coef = float(theta[j])
            feat_rows.append({
                "scope": scope,
                "feature": fname,
                "coef": coef,
                "odds_ratio": float(np.exp(np.clip(coef, -20.0, 20.0))),
                "se": float(se[j]),
                "z_score": float(z_score[j]),
                "p_value": float(p_value[j]),
                "n_is": int(len(sub_is)),
            })

    ranking_feature_df = pd.DataFrame(feat_rows)

    def _predict(model_key: str, df_sub: pd.DataFrame) -> np.ndarray:
        fnames, mu, sd_safe, theta = fitted_models[model_key]
        X_raw = feats_all.loc[df_sub.index, fnames].to_numpy(float)
        X_std = (X_raw - mu) / sd_safe
        return expit(theta[0] + X_std @ theta[1:])

    if "all" not in fitted_models:
        return ranking_feature_df, pd.DataFrame()

    oos_pooled_score = pd.Series(_predict("all", oos_df), index=oos_df.index)
    oos_side_score = oos_pooled_score.copy()
    for sk in ("support", "resistance"):
        if sk in fitted_models:
            s_idx = oos_df.index[oos_df["side"] == sk]
            if len(s_idx):
                oos_side_score.loc[s_idx] = _predict(sk, oos_df.loc[s_idx])

    oos_rows = []
    for scope, sub_oos in [
        ("all", oos_df),
        ("support", oos_df[oos_df["side"] == "support"]),
        ("resistance", oos_df[oos_df["side"] == "resistance"]),
    ]:
        if len(sub_oos) < 5:
            continue
        for method, scores in [
            ("lexicographic_current", _lexicographic_score(sub_oos)),
            ("linear_is_pooled", oos_pooled_score.loc[sub_oos.index].to_numpy()),
            ("linear_is_by_side", oos_side_score.loc[sub_oos.index].to_numpy()),
        ]:
            rec = {"scope": scope, "method": method}
            rec.update(_quintile_spread_for_score(sub_oos, scores))
            oos_rows.append(rec)

    ranking_oos_compare_df = pd.DataFrame(oos_rows)
    return ranking_feature_df, ranking_oos_compare_df


def compare_support_stop_variants(
    data_dict: Dict[str, pd.DataFrame],
    events_df: pd.DataFrame,
    cfg: BacktestConfig = BacktestConfig(),
    horizons: Sequence[int] = (40, 60),
    min_touches: Optional[int] = 3,
    min_clean_touch_ratio: Optional[float] = 0.5,
    vol_buckets: Optional[Sequence[str]] = ("low", "mid"),
) -> pd.DataFrame:
    """Compare nearest floor vs. Rank #1 structural stop and Rank #1 support-only entries."""
    variants = [
        ("nearest_floor_baseline", "nearest", False),
        ("nearest_entry_rank1_stop", "rank1_high", False),
        ("rank1_support_only", "rank1_high", True),
    ]
    rows = []
    for h in horizons:
        for vname, smode, r1_only in variants:
            _, ov, _ = simulate_trades(
                data_dict,
                events_df,
                cfg=cfg,
                min_touches=min_touches,
                min_clean_touch_ratio=min_clean_touch_ratio,
                vol_buckets=vol_buckets,
                target_mode="rank1_high",
                exclude_stale_targets=True,
                horizon_n_override=h,
                stop_mode=smode,
                rank1_support_only=r1_only,
            )
            rows.append({
                "horizon_n": int(h),
                "variant": vname,
                "n_trades": ov["n_trades"],
                "avg_initial_rr": ov["avg_initial_rr"],
                "win_rate": ov["win_rate"],
                "expectancy_r": ov["expectancy_r"],
                "profit_factor": ov["profit_factor"],
                "max_drawdown_r": ov["max_drawdown_r"],
                "total_r": ov["total_r"],
                "max_concurrent_open": ov["max_concurrent_open"],
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------- report export bundle
def _df_to_md(df: pd.DataFrame, round_digits: int = 4) -> str:
    if df is None or df.empty:
        return "_No data._"
    disp = df.copy()
    num_cols = disp.select_dtypes(include=[np.number]).columns
    disp[num_cols] = disp[num_cols].round(round_digits)
    try:
        return disp.to_markdown()
    except Exception:
        return "```\n" + disp.to_string() + "\n```"


def export_report_bundle(
    reports_dir: Path | str,
    universe: str,
    p: Params,
    cfg: BacktestConfig,
    summary_df: pd.DataFrame,
    spread_df: pd.DataFrame,
    slices: Dict[str, pd.DataFrame],
    grid_df: Optional[pd.DataFrame] = None,
    plateau: Optional[dict] = None,
    oos_locked_stats: Optional[dict] = None,
    trade_unfiltered: Optional[Tuple[dict, pd.DataFrame]] = None,
    trade_filtered: Optional[Tuple[dict, pd.DataFrame]] = None,
    trade_strict: Optional[Tuple[dict, pd.DataFrame]] = None,
    staleness_unfiltered: Optional[pd.DataFrame] = None,
    staleness_filtered: Optional[pd.DataFrame] = None,
    min_rr_sweep_df: Optional[pd.DataFrame] = None,
    structural_horizon_df: Optional[pd.DataFrame] = None,
    ranking_feature_df: Optional[pd.DataFrame] = None,
    ranking_oos_compare_df: Optional[pd.DataFrame] = None,
    support_stop_compare_df: Optional[pd.DataFrame] = None,
    date_range: str = "",
    runtime_sec: Optional[float] = None,
    chart_paths: Optional[Sequence[Path | str]] = None,
    timestamp: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Write a self-contained Markdown report and ZIP bundle (report + PNG charts).

    Returns `(md_path, zip_path)`.
    """
    rdir = Path(reports_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"backtest_report_{universe}_{ts}"
    md_path = rdir / f"{stem}.md"
    zip_path = rdir / f"{stem}.zip"

    lines = [
        f"# Backtest Report — `{universe}` ({ts})",
        "",
        "## 1. Run Metadata",
        f"- **Universe:** `{universe}`",
        f"- **Date range:** {date_range or 'n/a'}",
        f"- **Runtime (s):** {f'{runtime_sec:.1f}' if runtime_sec is not None else 'n/a'}",
        f"- **Params:** `{asdict(p)}`",
        f"- **BacktestConfig:** `{asdict(cfg)}`",
        "",
        "## 2. Event Study & Control Baseline",
        _df_to_md(summary_df),
        "",
        "## 3. Strength Metric Quintile Spreads (Q5 - Q1)",
        _df_to_md(spread_df),
        "",
        "## 4. Slice Breakdowns",
    ]
    for col, tbl in slices.items():
        lines.extend([f"### {col}", _df_to_md(tbl), ""])

    lines.append("## 5. Walk-Forward Grid Search (IS -> OOS)")
    if grid_df is not None and not grid_df.empty:
        lines.append(_df_to_md(grid_df))
    else:
        lines.append("_Grid search not run._")
    if plateau:
        lines.extend(["", f"**Selected plateau:** `{plateau}`"])
    if oos_locked_stats:
        lines.extend(["", f"**Locked OOS stats:** `{oos_locked_stats}`"])
    lines.append("")

    lines.append("## 6. OOS Trade-Rule Summary")
    if trade_unfiltered is not None:
        ov, by_r = trade_unfiltered
        lines.extend([
            "### Unfiltered Baseline",
            _df_to_md(pd.Series(ov).to_frame("value")),
            "",
            "#### By MA Regime",
            _df_to_md(by_r),
            "",
        ])
    if trade_filtered is not None:
        ov, by_r = trade_filtered
        lines.extend([
            "### Filtered (High-Signal)",
            _df_to_md(pd.Series(ov).to_frame("value")),
            "",
            "#### By MA Regime",
            _df_to_md(by_r),
            "",
        ])
    if trade_strict is not None:
        ov, by_r = trade_strict
        lines.extend([
            "### Strict OOS (confirm_close, fixed 2R, 10 bps, max 10 pos)",
            _df_to_md(pd.Series(ov).to_frame("value")),
            "",
            "#### By MA Regime",
            _df_to_md(by_r),
            "",
        ])

    if staleness_unfiltered is not None or staleness_filtered is not None or min_rr_sweep_df is not None:
        lines.append("## 7. Fresh vs. Stale & Crowding (`min_rr`) Sweep")
        if staleness_unfiltered is not None:
            lines.extend(["### Staleness Slice (Unfiltered)", _df_to_md(staleness_unfiltered), ""])
        if staleness_filtered is not None:
            lines.extend(["### Staleness Slice (High-Signal Filtered)", _df_to_md(staleness_filtered), ""])
        if min_rr_sweep_df is not None:
            lines.extend(["### Crowding Filter (`min_rr`) Sweep — OOS High-Signal (`nearest_high`)",
                          _df_to_md(min_rr_sweep_df), ""])

    if structural_horizon_df is not None:
        lines.extend([
            "## 8. Longer-Horizon Structural Target Check (OOS, `horizon_n=40` & `60`)",
            _df_to_md(structural_horizon_df),
            "",
        ])

    has_ranking = (
        (ranking_feature_df is not None and not ranking_feature_df.empty)
        or (ranking_oos_compare_df is not None and not ranking_oos_compare_df.empty)
    )
    if has_ranking:
        lines.append("## 9. Band-Ranking & Feature Importance (IS -> OOS)")
        if ranking_feature_df is not None and not ranking_feature_df.empty:
            lines.extend(["### Multivariate L2 Logistic Coefficients (In-Sample)",
                          _df_to_md(ranking_feature_df), ""])
        if ranking_oos_compare_df is not None and not ranking_oos_compare_df.empty:
            lines.extend(["### OOS Ranking Method Comparison (Quintile Spreads)",
                          _df_to_md(ranking_oos_compare_df), ""])

    has_stop_cmp = support_stop_compare_df is not None and not support_stop_compare_df.empty
    if has_stop_cmp:
        lines.extend([
            "## 10. Nearest vs. Rank #1 Support & Structural Stop (OOS)",
            _df_to_md(support_stop_compare_df),
            "",
        ])

    bundled_charts = [Path(cp) for cp in (chart_paths or []) if Path(cp).exists()]
    charts_sec = 9 + int(has_ranking) + int(has_stop_cmp)
    lines.append(f"## {charts_sec}. Bundled Charts")
    if bundled_charts:
        for cp in bundled_charts:
            lines.append(f"- `{cp.name}`")
    else:
        lines.append("_No charts bundled._")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(md_path, arcname=md_path.name)
        for cp in bundled_charts:
            zf.write(cp, arcname=cp.name)

    return md_path, zip_path
