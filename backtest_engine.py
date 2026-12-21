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

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
    entry_mode: str = "limit"          # 'limit' (band edge) or 'confirm' (approach close)
    target_r: float = 2.0              # fixed R-multiple target for trade overlay
    use_next_level_target: bool = True # use nearest opposing level target when available
    include_shorts: bool = False       # trade overlay: long support (+ optional short resistance)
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
        levels, _ = add_strength(df_win, atr_win, levels, p)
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

                # Nearest opposing level for optional trade-rule target
                if side == "support":
                    opps = [o["band_lo"] for o in active_levels if o["band_lo"] > entry_ref]
                    next_target = min(opps) if opps else np.nan
                else:
                    opps = [o["band_hi"] for o in active_levels if o["band_hi"] < entry_ref]
                    next_target = max(opps) if opps else np.nan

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
                    "touch_number": touch_num,
                    "touch_bucket": "3+" if touch_num >= 3 else str(touch_num),
                    "vol_share_pct": lv["vol_share_pct"],
                    "vol_per_atr_pct": lv["vol_per_atr_pct"],
                    "avg_rel_vol": lv["avg_rel_vol"],
                    "avg_reaction_atr": lv["avg_reaction_atr"],
                    "violation_count": lv["violation_count"],
                    "clean_touch_ratio": lv["clean_touch_ratio"],
                    "bars_since": lv["bars_since"],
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
def run_backtest(
    data_dict: Dict[str, pd.DataFrame],
    p: Params = Params(),
    cfg: BacktestConfig = BacktestConfig(),
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Run point-in-time event study and control matching across a universe of tickers."""
    items = list(data_dict.items())
    if show_progress:
        try:
            from tqdm.auto import tqdm
            items = tqdm(items, desc=f"p_atr={p.pivot_atr} c_atr={p.cluster_atr} {p.level_mode}")
        except ImportError:
            pass

    frames: List[pd.DataFrame] = []
    ctrl_pool: List[dict] = []
    for ticker, df in items:
        ev_df, cpool = run_ticker_events(ticker, df, p=p, cfg=cfg)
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
    by_cols = list(by_cols or ["ma_regime", "level_mode", "is_flipped", "touch_bucket", "vol_bucket", "side"])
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
    level_modes: Sequence[str] = ("mixed", "split"),
    date_end: Optional[str] = None,
) -> pd.DataFrame:
    """Run coarse parameter sensitivity grid (defaults to In-Sample <= is_end_date)."""
    cutoff = date_end if date_end is not None else cfg.is_end_date
    rows = []
    for lm in level_modes:
        for pa in pivot_atrs:
            for ca in cluster_atrs:
                p = replace(base_params, pivot_atr=pa, cluster_atr=ca, level_mode=lm)
                ev = run_backtest(data_dict, p=p, cfg=cfg, date_end=cutoff)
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
            "n_trades": 0, "win_rate": np.nan, "expectancy_r": np.nan,
            "profit_factor": np.nan, "max_drawdown_r": np.nan, "total_r": 0.0,
        }
    r = trades["pnl_r"].to_numpy(float)
    wins = r[r > 0]
    losses = r[r < 0]
    pf = float(wins.sum() / abs(losses.sum())) if losses.size and abs(losses.sum()) > 0 else np.inf
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    max_dd = float(np.max(peak - eq)) if len(eq) else 0.0
    return {
        "n_trades": int(len(r)),
        "win_rate": float((r > 0).mean()),
        "expectancy_r": float(r.mean()),
        "profit_factor": pf,
        "max_drawdown_r": max_dd,
        "total_r": float(r.sum()),
    }


def simulate_trades(
    data_dict: Dict[str, pd.DataFrame],
    events_df: pd.DataFrame,
    cfg: BacktestConfig = BacktestConfig(),
) -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Simulate simple trade-rule overlay on event study rows.

    Long near support (and optional short near resistance when `cfg.include_shorts`).
    Stop hits first on ambiguous daily bars where both stop and target trigger.
    """
    if events_df.empty:
        return pd.DataFrame(), _compute_trade_stats(pd.DataFrame()), pd.DataFrame()

    arrays = {
        t: (df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float))
        for t, df in data_dict.items()
    }

    rows = []
    ev_sorted = events_df.sort_values("date")
    for _, ev in ev_sorted.iterrows():
        side = ev["side"]
        if side == "resistance" and not cfg.include_shorts:
            continue
        hi_arr, lo_arr, cl_arr = arrays[ev["ticker"]]
        b = int(ev["bar_idx"])
        a_b = float(ev["atr"])
        if not np.isfinite(a_b) or a_b <= 0:
            continue

        if side == "support":
            entry = float(ev["band_hi"]) if cfg.entry_mode == "limit" else float(ev["approach_close"])
            stop = float(ev["band_lo"]) - cfg.break_m_atr * a_b
            risk = entry - stop
            if risk <= 0:
                continue
            target = entry + cfg.target_r * risk
            if cfg.use_next_level_target and pd.notna(ev.get("next_target")):
                nt = float(ev["next_target"])
                if nt > entry:
                    target = nt
            direction = 1.0
        else:
            entry = float(ev["band_lo"]) if cfg.entry_mode == "limit" else float(ev["approach_close"])
            stop = float(ev["band_hi"]) + cfg.break_m_atr * a_b
            risk = stop - entry
            if risk <= 0:
                continue
            target = entry - cfg.target_r * risk
            if cfg.use_next_level_target and pd.notna(ev.get("next_target")):
                nt = float(ev["next_target"])
                if nt < entry:
                    target = nt
            direction = -1.0

        end = min(b + 1 + cfg.horizon_n, len(cl_arr))
        if end <= b + 1:
            continue

        exit_px = float(cl_arr[end - 1])
        exit_reason = "time"
        bars_held = end - 1 - b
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
                bars_held = f - b
                break
            if hit_tgt:
                exit_px = target
                exit_reason = "target"
                bars_held = f - b
                break

        pnl_r = direction * (exit_px - entry) / risk
        rows.append({
            "ticker": ev["ticker"],
            "date": ev["date"],
            "side": side,
            "ma_regime": ev["ma_regime"],
            "entry": entry,
            "stop": stop,
            "target": target,
            "exit_px": exit_px,
            "exit_reason": exit_reason,
            "bars_held": bars_held,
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
