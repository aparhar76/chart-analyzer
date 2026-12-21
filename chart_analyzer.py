#!/usr/bin/env python3
"""
chart_analyzer.py - turn a price chart into comparable numbers.

For each ticker: finds ATR-scaled swing pivots, clusters them into
support/resistance levels, fits envelope trend lines on log prices, and
reports metrics (distance to levels in ATR units, slope in %/bar, channel
position, MA regime, breakout state). Optionally saves an annotated chart.

Usage:
    python chart_analyzer.py AAPL MSFT NVDA --period 2y
    python chart_analyzer.py AAPL --pivot-atr 2.0 --cluster-atr 1.0
    python chart_analyzer.py AAPL --level-mode split   # support from lows only, resistance from highs only
    python chart_analyzer.py --demo            # synthetic data, no network

Deps: pandas numpy scipy yfinance mplfinance  (optional: trendln for --crosscheck)

Level strength (three separate measures, no blended score): share of volume traded
in the level's zone, relative volume on its pivot bars, and average price reaction
after each touch in ATRs. See add_strength() for exact definitions.

Caveat: pivots are only confirmed after price moves away from them, so any
backtest must only use a pivot from the bar it was confirmed, not the bar it
occurred on, or it will look better than it is.
"""
import argparse
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import theilslopes


# ----------------------------------------------------------------- parameters
@dataclass
class Params:
    atr_n: int = 14            # ATR period
    pivot_atr: float = 1.5     # pivot prominence, in ATRs
    pivot_distance: int = 3    # min bars between pivots
    cluster_atr: float = 0.75  # S/R clustering tolerance, in ATRs
    min_touches: int = 2       # pivots needed to call a cluster a level
    trend_lookback: int = 252  # bars considered for trend lines
    n_pivots_trend: int = 4    # most recent pivots used per trend line
    breakout_atr: float = 0.5  # close beyond line by this many ATRs = breakout
    envelope: bool = True      # shift lines to touch outermost pivots
    level_mode: str = "mixed"  # 'mixed': highs+lows pooled; 'split': support=lows only, resistance=highs only
    rel_vol_window: int = 50   # bars used for the relative-volume baseline
    reaction_bars: int = 10    # bars after a pivot over which reaction is measured
    zone_min_atr: float = 0.5  # minimum width (ATRs) of the zone used for volume-at-price
    recency_halflife: int = 126  # exponential decay half-life in bars for level center (0 = equal weights)


# ----------------------------------------------------------------------- data
def load_prices(ticker: str, period: str = "2y") -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.empty:
        raise ValueError(f"no data returned for {ticker}")
    return df


def demo_prices(seed: int = 7, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = 0.0004 + 0.0025 * np.sin(np.linspace(0, 6 * np.pi, n))
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.012, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
    span = np.abs(rng.normal(0, 0.008, n)) + 0.003
    high = np.maximum(open_, close) * (1 + span)
    low = np.minimum(open_, close) * (1 - span)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close,
                         "Volume": 1e6 * rng.lognormal(0, 0.4, n)}, index=idx)


# ----------------------------------------------------------------- indicators
def compute_atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()  # Wilder


def compute_vol_bucket(df: pd.DataFrame, atr: pd.Series, window: int = 252, min_bars: int = 60) -> str:
    """Causal volatility tertile of the current bar's ATR/Close over trailing bars.

    Returns 'low', 'mid', 'high', or 'n/a' if fewer than `min_bars` valid values exist.
    """
    atr_pct_all = (atr / df["Close"]).replace([np.inf, -np.inf], np.nan)
    if len(atr_pct_all) == 0 or not np.isfinite(atr_pct_all.iloc[-1]):
        return "n/a"
    trail = atr_pct_all.iloc[-min(len(atr_pct_all), window):].dropna()
    if len(trail) < min_bars:
        return "n/a"
    q1, q2 = np.quantile(trail.to_numpy(float), [1.0 / 3.0, 2.0 / 3.0])
    cur = float(atr_pct_all.iloc[-1])
    if cur <= q1:
        return "low"
    if cur <= q2:
        return "mid"
    return "high"


# --------------------------------------------------------------------- pivots
def find_pivots(df: pd.DataFrame, atr: pd.Series, p: Params):
    """Strictly causal, single-pass ZigZag-style swing-pivot detector.

    A candidate swing high at bar `i` is only confirmed at the first bar `t > i`
    where `Low[t] <= High[i] - p.pivot_atr * atr[i]`. Symmetrically, a candidate
    swing low at bar `i` is only confirmed at the first bar `t > i` where
    `High[t] >= Low[i] + p.pivot_atr * atr[i]`. Confirmed same-side pivots must
    also be separated by at least `p.pivot_distance` bars.

    Bars where `atr` is NaN (warmup period) are skipped so no future ATR values
    leak backward.

    Returns:
        ((hi_idx, hi_confirm), (lo_idx, lo_confirm)) where each element is a
        1-D int numpy array. An external backtest can precompute pivots once per
        ticker and filter at any bar `t` with:
            hi_t = hi_idx[hi_confirm <= t]
            lo_t = lo_idx[lo_confirm <= t]
    """
    n = len(df)
    hi_arr = df["High"].to_numpy(float)
    lo_arr = df["Low"].to_numpy(float)
    atr_arr = np.asarray(atr, dtype=float)

    hi_pivots, hi_confirms = [], []
    lo_pivots, lo_confirms = [], []
    last_hi = -1
    last_lo = -1

    mode = None  # None (initial), 'seeking_high', 'seeking_low'
    cand_hi = cand_lo = -1
    cand_hi_px = cand_lo_px = np.nan
    cand_hi_thr = cand_lo_thr = np.nan

    for t in range(n):
        a = atr_arr[t]
        if not np.isfinite(a):
            continue
        h = hi_arr[t]
        l = lo_arr[t]

        if mode is None:
            if cand_hi == -1:
                cand_hi = cand_lo = t
                cand_hi_px, cand_hi_thr = h, p.pivot_atr * a
                cand_lo_px, cand_lo_thr = l, p.pivot_atr * a
                continue

            if h > cand_hi_px:
                cand_hi = t
                cand_hi_px, cand_hi_thr = h, p.pivot_atr * a
            if l < cand_lo_px:
                cand_lo = t
                cand_lo_px, cand_lo_thr = l, p.pivot_atr * a

            hi_confirmed = (t > cand_hi) and (l <= cand_hi_px - cand_hi_thr)
            lo_confirmed = (t > cand_lo) and (h >= cand_lo_px + cand_lo_thr)

            if hi_confirmed and not lo_confirmed:
                hi_pivots.append(cand_hi)
                hi_confirms.append(t)
                last_hi = cand_hi
                mode = "seeking_low"
                sub = lo_arr[cand_hi + 1: t + 1]
                cand_lo = cand_hi + 1 + int(np.argmin(sub))
                cand_lo_px = lo_arr[cand_lo]
                cand_lo_thr = p.pivot_atr * atr_arr[cand_lo] if np.isfinite(atr_arr[cand_lo]) else p.pivot_atr * a
            elif lo_confirmed and not hi_confirmed:
                lo_pivots.append(cand_lo)
                lo_confirms.append(t)
                last_lo = cand_lo
                mode = "seeking_high"
                sub = hi_arr[cand_lo + 1: t + 1]
                cand_hi = cand_lo + 1 + int(np.argmax(sub))
                cand_hi_px = hi_arr[cand_hi]
                cand_hi_thr = p.pivot_atr * atr_arr[cand_hi] if np.isfinite(atr_arr[cand_hi]) else p.pivot_atr * a
            elif hi_confirmed and lo_confirmed:
                # Both thresholds breached on the same bar; pick whichever occurred earlier.
                if cand_hi <= cand_lo:
                    hi_pivots.append(cand_hi)
                    hi_confirms.append(t)
                    last_hi = cand_hi
                    mode = "seeking_low"
                    sub = lo_arr[cand_hi + 1: t + 1]
                    cand_lo = cand_hi + 1 + int(np.argmin(sub))
                    cand_lo_px = lo_arr[cand_lo]
                    cand_lo_thr = p.pivot_atr * atr_arr[cand_lo] if np.isfinite(atr_arr[cand_lo]) else p.pivot_atr * a
                else:
                    lo_pivots.append(cand_lo)
                    lo_confirms.append(t)
                    last_lo = cand_lo
                    mode = "seeking_high"
                    sub = hi_arr[cand_lo + 1: t + 1]
                    cand_hi = cand_lo + 1 + int(np.argmax(sub))
                    cand_hi_px = hi_arr[cand_hi]
                    cand_hi_thr = p.pivot_atr * atr_arr[cand_hi] if np.isfinite(atr_arr[cand_hi]) else p.pivot_atr * a

        elif mode == "seeking_high":
            if h > cand_hi_px:
                cand_hi = t
                cand_hi_px, cand_hi_thr = h, p.pivot_atr * a
            elif (t > cand_hi) and (l <= cand_hi_px - cand_hi_thr):
                if last_hi == -1 or (cand_hi - last_hi) >= p.pivot_distance:
                    hi_pivots.append(cand_hi)
                    hi_confirms.append(t)
                    last_hi = cand_hi
                mode = "seeking_low"
                sub = lo_arr[cand_hi + 1: t + 1]
                cand_lo = cand_hi + 1 + int(np.argmin(sub))
                cand_lo_px = lo_arr[cand_lo]
                cand_lo_thr = p.pivot_atr * atr_arr[cand_lo] if np.isfinite(atr_arr[cand_lo]) else p.pivot_atr * a

        else:  # seeking_low
            if l < cand_lo_px:
                cand_lo = t
                cand_lo_px, cand_lo_thr = l, p.pivot_atr * a
            elif (t > cand_lo) and (h >= cand_lo_px + cand_lo_thr):
                if last_lo == -1 or (cand_lo - last_lo) >= p.pivot_distance:
                    lo_pivots.append(cand_lo)
                    lo_confirms.append(t)
                    last_lo = cand_lo
                mode = "seeking_high"
                sub = hi_arr[cand_lo + 1: t + 1]
                cand_hi = cand_lo + 1 + int(np.argmax(sub))
                cand_hi_px = hi_arr[cand_hi]
                cand_hi_thr = p.pivot_atr * atr_arr[cand_hi] if np.isfinite(atr_arr[cand_hi]) else p.pivot_atr * a

    return (
        (np.asarray(hi_pivots, dtype=int), np.asarray(hi_confirms, dtype=int)),
        (np.asarray(lo_pivots, dtype=int), np.asarray(lo_confirms, dtype=int)),
    )


# ------------------------------------------------------------ support/resist.
LEVEL_COLS = ["price", "band_lo", "band_hi", "touches", "n_highs", "n_lows", "mix",
              "role", "last_idx", "bars_since", "members",
              "vol_share_pct", "vol_per_atr_pct", "avg_rel_vol", "avg_reaction_atr",
              "violation_count", "clean_touch_ratio", "is_flipped", "high_signal"]


def _cluster(pts, tol_log, min_touches):
    """Complete-linkage 1-D clustering of (idx, price, kind) tuples in log-price space.

    Strictly guarantees log(band_hi) - log(band_lo) <= tol_log for every cluster
    (no band chaining).
    """
    if not pts:
        return []
    if len(pts) == 1:
        return [pts] if min_touches <= 1 else []
    pts = sorted(pts, key=lambda t: t[1])
    log_p = np.log(np.array([q[1] for q in pts], dtype=float))[:, None]
    Z = linkage(pdist(log_p, metric="euclidean"), method="complete")
    labels = fcluster(Z, t=tol_log, criterion="distance")
    groups = {}
    for pt, lbl in zip(pts, labels):
        groups.setdefault(int(lbl), []).append(pt)
    return [g for g in groups.values() if len(g) >= min_touches]


def cluster_levels(df, hi, lo, atr, p: Params) -> pd.DataFrame:
    """Group pivot prices in log space using complete-linkage clustering.

    Uses a scale-invariant tolerance:
        tol_log = p.cluster_atr * median(atr / Close)
    over available history in `df`, strictly guaranteeing
    `log(band_hi) - log(band_lo) <= tol_log` for every cluster.

    Each level's center `price` is an exponentially recency-weighted mean of its
    member pivot prices (controlled by `p.recency_halflife`; set to 0 for equal
    weights).
    """
    H = [(int(i), float(df["High"].iloc[i]), "H") for i in hi]
    L = [(int(i), float(df["Low"].iloc[i]), "L") for i in lo]
    atr_pct = (atr / df["Close"]).replace([np.inf, -np.inf], np.nan).dropna()
    tol_log = float(p.cluster_atr * atr_pct.median()) if len(atr_pct) else 0.0
    if p.level_mode == "split":
        groups = [(g, "support") for g in _cluster(L, tol_log, p.min_touches)] + \
                 [(g, "resistance") for g in _cluster(H, tol_log, p.min_touches)]
    else:
        groups = [(g, "both") for g in _cluster(H + L, tol_log, p.min_touches)]

    n = len(df)
    last_bar = n - 1
    rows = []
    for g, role in groups:
        prices = np.array([q[1] for q in g], dtype=float)
        idxs = np.array([q[0] for q in g], dtype=float)
        if p.recency_halflife and p.recency_halflife > 0:
            weights = np.exp(-np.log(2.0) * (last_bar - idxs) / p.recency_halflife)
            center = float(np.average(prices, weights=weights))
        else:
            center = float(np.mean(prices))
        nh = sum(q[2] == "H" for q in g)
        nl = len(g) - nh
        last = max(q[0] for q in g)
        rows.append(dict(price=center, band_lo=float(prices.min()), band_hi=float(prices.max()),
                         touches=len(g), n_highs=nh, n_lows=nl, mix=f"{nl}L/{nh}H",
                         role=role, last_idx=last, bars_since=last_bar - last,
                         members=sorted(g), is_flipped=bool(nh > 0 and nl > 0),
                         high_signal=False))
    out = pd.DataFrame(rows, columns=LEVEL_COLS)
    return out.sort_values("price").reset_index(drop=True)


def add_strength(df, atr, levels, p: Params, vol_bucket: str = "n/a"):
    """Add separate strength, chop/violation, and high-signal flags to each level.

    vol_share_pct      % of all volume in the history traded inside the level's zone.
                       Daily volume is spread evenly across each bar's high-low range
                       (an approximation; a true volume profile needs intraday data).
                       Zone = the band, widened to at least zone_min_atr ATRs.
    vol_per_atr_pct    vol_share_pct divided by zone width in ATRs, so wide bands
                       don't win just for being wide.
    avg_rel_vol        Mean of (volume on each member pivot bar / prior-N-bar average).
    avg_reaction_atr   Mean move away from each member pivot over the next
                       reaction_bars bars, in ATRs. Strictly point-in-time: only
                       pivots with `idx + reaction_bars <= len(df) - 1` are included.
    violation_count    Number of bars after the level's first member pivot where
                       Close crosses decisively from one side of the band to the
                       other (by > 0.25 * atr[t] beyond the opposite band edge).
    clean_touch_ratio  touches / (touches + violation_count).
    high_signal        True when touches >= 3, clean_touch_ratio >= 0.5, and
                       vol_bucket in ('low', 'mid').

    Returns (levels, pivot_stats) where pivot_stats[(idx, kind)] = (rel_vol, reaction_atr).
    """
    pstats = {}
    if levels.empty:
        return levels, pstats
    n = len(df)
    hi = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    close_arr = df["Close"].to_numpy(float)
    vol = df["Volume"].to_numpy(float)
    atr_f = np.asarray(atr, dtype=float)
    a_now = float(atr.iloc[-1])
    base = df["Volume"].shift(1).rolling(p.rel_vol_window, min_periods=20).mean().to_numpy(float)
    total = np.nansum(vol)
    rng = hi - lo
    N = p.reaction_bars
    if "high_signal" in levels.columns:
        levels["high_signal"] = levels["high_signal"].astype("boolean").fillna(False).astype(bool)
    if "is_flipped" in levels.columns:
        levels["is_flipped"] = levels["is_flipped"].astype("boolean").fillna(False).astype(bool)

    for lid, lv in levels.iterrows():
        # --- volume at price
        mid = (lv["band_hi"] + lv["band_lo"]) / 2
        width = max(lv["band_hi"] - lv["band_lo"], p.zone_min_atr * a_now)
        zlo, zhi = mid - width / 2, mid + width / 2
        overlap = np.clip(np.minimum(hi, zhi) - np.maximum(lo, zlo), 0, None)
        frac = np.where(rng > 0, overlap / np.where(rng > 0, rng, 1.0),
                        ((lo >= zlo) & (lo <= zhi)).astype(float))
        if total > 0:
            share = float(np.nansum(vol * frac) / total * 100)
            levels.loc[lid, "vol_share_pct"] = share
            levels.loc[lid, "vol_per_atr_pct"] = share / (width / a_now)

        # --- per-pivot relative volume and reaction
        rvs, rxs = [], []
        for idx, price, kind in lv["members"]:
            rel = vol[idx] / base[idx] if base[idx] and not np.isnan(base[idx]) and base[idx] > 0 else np.nan
            if idx + N <= n - 1 and np.isfinite(atr_f[idx]) and atr_f[idx] > 0:
                if kind == "H":
                    rx = (price - lo[idx + 1: idx + 1 + N].min()) / atr_f[idx]
                else:
                    rx = (hi[idx + 1: idx + 1 + N].max() - price) / atr_f[idx]
            else:
                rx = np.nan
            pstats[(idx, kind)] = (rel, rx)
            rvs.append(rel)
            rxs.append(rx)
        if np.isfinite(rvs).any():
            levels.loc[lid, "avg_rel_vol"] = float(np.nanmean(rvs))
        if np.isfinite(rxs).any():
            levels.loc[lid, "avg_reaction_atr"] = float(np.nanmean(rxs))

        # --- violation / chop metrics after the first member pivot
        first_idx = min(q[0] for q in lv["members"])
        band_lo, band_hi = float(lv["band_lo"]), float(lv["band_hi"])
        start = max(1, first_idx + 1)
        if start < n:
            c_prev = close_arr[start - 1: n - 1]
            c_curr = close_arr[start:n]
            a_curr = atr_f[start:n]
            valid = np.isfinite(a_curr)
            cross_down = (c_prev > band_hi) & (c_curr < band_lo - 0.25 * a_curr) & valid
            cross_up = (c_prev < band_lo) & (c_curr > band_hi + 0.25 * a_curr) & valid
            violations = int(np.sum(cross_down | cross_up))
        else:
            violations = 0
        touches = int(lv["touches"])
        clean_ratio = float(touches / (touches + violations)) if (touches + violations) > 0 else np.nan
        levels.loc[lid, "violation_count"] = violations
        levels.loc[lid, "clean_touch_ratio"] = clean_ratio
        levels.loc[lid, "high_signal"] = bool(
            (touches >= 3)
            and np.isfinite(clean_ratio)
            and (clean_ratio >= 0.5)
            and (vol_bucket in ("low", "mid"))
        )
    return levels, pstats


def members_table(df, out, ticker) -> pd.DataFrame:
    """One row per pivot per level, with its distance from the level line in ATRs."""
    near = {v: k for k, v in out["nearest"].items() if v is not None}
    a = out["atr"]
    rows = []
    for lid, lv in out["levels"].iterrows():
        for idx, price, kind in lv["members"]:
            rel, rx = out["pstats"].get((idx, kind), (np.nan, np.nan))
            rows.append(dict(ticker=ticker, level_id=lid, level_price=round(lv["price"], 2),
                             role=lv["role"], nearest=near.get(lid, ""),
                             band_lo=round(lv["band_lo"], 2), band_hi=round(lv["band_hi"], 2),
                             member_date=df.index[idx].date(), member_price=round(price, 2),
                             kind=kind, off_level_atr=round((price - lv["price"]) / a, 2),
                             rel_vol=round(rel, 2) if pd.notna(rel) else np.nan,
                             reaction_atr=round(rx, 2) if pd.notna(rx) else np.nan))
    return pd.DataFrame(rows)


def strength_metrics(prefix, row) -> dict:
    keys = {"vol_share_pct": "vol_share_pct", "vol_per_atr_pct": "vol_per_atr_pct",
            "avg_rel_vol": "rel_vol", "avg_reaction_atr": "reaction_atr",
            "violation_count": "violations", "clean_touch_ratio": "clean_touch_ratio"}
    out = {}
    for k, short in keys.items():
        if row is not None and pd.notna(row[k]):
            out[f"{prefix}_{short}"] = int(row[k]) if k == "violation_count" else round(float(row[k]), 2)
        else:
            out[f"{prefix}_{short}"] = np.nan
    return out


# ----------------------------------------------------------------- trendlines
def fit_trend(idx, prices, p: Params, side: str):
    """Robust log-price trend line through recent pivots via Theil-Sen regression.

    Fits `(x, log(price))` using `scipy.stats.theilslopes` so a single outlier
    pivot does not distort the slope. `r2` is computed against the unshifted
    Theil-Sen fit (before any envelope shift) as:
        r2 = 1 - var(resid) / var(log(price))
    If `p.envelope` is True, the intercept is then shifted to touch the outermost
    pivot (`+max(resid)` for 'upper', `+min(resid)` for 'lower').

    side: 'upper' or 'lower'.
    """
    idx = np.asarray(idx)
    idx = idx[idx >= len(prices) - p.trend_lookback][-p.n_pivots_trend:]
    if len(idx) < 3:
        return None
    x = idx.astype(float)
    y = np.log(prices[idx])
    res = theilslopes(y, x)
    slope, icpt = float(res.slope), float(res.intercept)
    resid = y - (slope * x + icpt)
    r2 = float(1 - resid.var() / y.var()) if y.var() > 0 else 0.0
    if p.envelope:  # shift so the line touches the outermost pivot
        icpt += float(resid.max() if side == "upper" else resid.min())
    return dict(slope=slope, icpt=icpt, r2=r2, start=int(idx[0]), n_pivots=len(idx))


def line_at(L, i):
    return float(np.exp(L["slope"] * i + L["icpt"]))


# ------------------------------------------------------------------- analysis
def analyze(df: pd.DataFrame, p: Params) -> dict:
    if len(df) < max(p.atr_n * 4, 60):
        raise ValueError("not enough history")
    atr = compute_atr(df, p.atr_n)
    (hi, hi_confirm), (lo, lo_confirm) = find_pivots(df, atr, p)
    last = len(df) - 1
    hi_mask = hi_confirm <= last
    lo_mask = lo_confirm <= last
    hi, hi_confirm = hi[hi_mask], hi_confirm[hi_mask]
    lo, lo_confirm = lo[lo_mask], lo_confirm[lo_mask]
    close, a = float(df["Close"].iloc[-1]), float(atr.iloc[-1])
    vol_bucket = compute_vol_bucket(df, atr)

    levels = cluster_levels(df, hi, lo, atr, p)
    levels, pstats = add_strength(df, atr, levels, p, vol_bucket=vol_bucket)
    sup = levels[(levels.price < close) & (levels.role != "resistance")]
    res = levels[(levels.price > close) & (levels.role != "support")]
    s = sup.iloc[-1] if len(sup) else None   # highest eligible level below price
    r = res.iloc[0] if len(res) else None    # lowest eligible level above price

    # Overhead R:R check from current close to nearest resistance relative to support stop
    support_rr_to_resist = np.nan
    support_crowded = False
    if s is not None and r is not None:
        support_stop = float(s["band_lo"]) - 0.5 * a
        risk = close - support_stop
        if risk > 0:
            support_rr_to_resist = round(float((float(r["price"]) - close) / risk), 2)
            support_crowded = bool(support_rr_to_resist < 1.5)

    upper = fit_trend(hi, df["High"].to_numpy(), p, "upper")
    lower = fit_trend(lo, df["Low"].to_numpy(), p, "lower")
    up_v = line_at(upper, last) if upper else np.nan
    lo_v = line_at(lower, last) if lower else np.nan

    chan_pos = (close - lo_v) / (up_v - lo_v) if (up_v - lo_v) >= 0.25 * a else np.nan
    if upper and close > up_v + p.breakout_atr * a:
        state = "breakout_up"
    elif lower and close < lo_v - p.breakout_atr * a:
        state = "breakdown"
    elif upper and lower:
        state = "inside_channel"
    else:
        state = "n/a"

    sma50 = df["Close"].rolling(50).mean()
    sma200 = df["Close"].rolling(200).mean()
    s50, s200 = sma50.iloc[-1], sma200.iloc[-1]
    if np.isnan(s200):
        regime = "n/a"
    elif close > s50 > s200:
        regime = "bull"
    elif close < s50 < s200:
        regime = "bear"
    else:
        regime = "mixed"
    sma50_slope = (np.log(s50 / sma50.iloc[-21]) / 20 * 100
                   if len(df) > 71 and not np.isnan(sma50.iloc[-21]) else np.nan)

    metrics = {
        "close": round(close, 2),
        "atr_pct": round(a / close * 100, 2),
        "vol_bucket": vol_bucket,
        "support": round(s.price, 2) if s is not None else np.nan,
        "support_touches": int(s.touches) if s is not None else 0,
        "support_mix": s["mix"] if s is not None else "",
        "support_band_lo": round(s.band_lo, 2) if s is not None else np.nan,
        "support_band_hi": round(s.band_hi, 2) if s is not None else np.nan,
        "dist_support_atr": round((close - s.price) / a, 2) if s is not None else np.nan,
        "support_is_flipped": bool(s["is_flipped"]) if s is not None else False,
        "support_high_signal": bool(s["high_signal"]) if s is not None else False,
        "support_rr_to_resist": support_rr_to_resist,
        "support_crowded": support_crowded,
        "resistance": round(r.price, 2) if r is not None else np.nan,
        "resistance_touches": int(r.touches) if r is not None else 0,
        "resistance_mix": r["mix"] if r is not None else "",
        "resistance_band_lo": round(r.band_lo, 2) if r is not None else np.nan,
        "resistance_band_hi": round(r.band_hi, 2) if r is not None else np.nan,
        "dist_resist_atr": round((r.price - close) / a, 2) if r is not None else np.nan,
        "resistance_is_flipped": bool(r["is_flipped"]) if r is not None else False,
        "resistance_high_signal": bool(r["high_signal"]) if r is not None else False,
        "upper_slope_pct_bar": round((np.exp(upper["slope"]) - 1) * 100, 3) if upper else np.nan,
        "lower_slope_pct_bar": round((np.exp(lower["slope"]) - 1) * 100, 3) if lower else np.nan,
        "upper_r2": round(upper["r2"], 2) if upper else np.nan,
        "lower_r2": round(lower["r2"], 2) if lower else np.nan,
        "channel_pos": round(chan_pos, 2) if not np.isnan(chan_pos) else np.nan,
        "channel_state": state,
        "ma_regime": regime,
        "sma50_slope_pct_bar": round(sma50_slope, 3) if not np.isnan(sma50_slope) else np.nan,
        "n_pivot_hi": len(hi),
        "n_pivot_lo": len(lo),
    }
    metrics.update(strength_metrics("support", s))
    metrics.update(strength_metrics("resistance", r))
    nearest = {"support": s.name if s is not None else None,
               "resistance": r.name if r is not None else None}
    return dict(metrics=metrics, levels=levels, hi=hi, lo=lo,
                hi_confirm=hi_confirm, lo_confirm=lo_confirm,
                atr=a, nearest=nearest, pstats=pstats,
                lines={"upper": upper, "lower": lower},
                sma50=sma50, sma200=sma200)


# ---------------------------------------------------------------- cross-check
def crosscheck_trendln(df: pd.DataFrame) -> str:
    """Optional sanity check against the trendln library (best-effort)."""
    try:
        import trendln
        (_, pmin, _, _), (_, pmax, _, _) = trendln.calc_support_resistance(
            (df["Low"], df["High"]), accuracy=1)
        n = len(df)
        lo_v = pmin[0] * (n - 1) + pmin[1]
        hi_v = pmax[0] * (n - 1) + pmax[1]
        return f"trendln best-fit support {lo_v:.2f}, resistance {hi_v:.2f} at last bar"
    except Exception as e:  # library missing or API differs
        return f"trendln cross-check unavailable ({type(e).__name__}: {e})"


# ----------------------------------------------------------------------- plot
def plot(df, out, path, ticker, bars=200):
    import mplfinance as mpf
    n = len(df)
    bars = min(bars, n)
    off = n - bars
    view = df.iloc[off:]
    close = float(df["Close"].iloc[-1])
    aps = []

    def add(series, **kw):
        vals = np.asarray(series, dtype=float)[off:]
        if np.isfinite(vals).any():
            aps.append(mpf.make_addplot(vals, **kw))

    add(out["sma50"], color="tab:blue", width=0.8)
    add(out["sma200"], color="tab:purple", width=0.8)
    for key, color in (("upper", "tab:red"), ("lower", "tab:green")):
        L = out["lines"][key]
        if L:
            vals = np.full(n, np.nan)
            xs = np.arange(L["start"], n)
            vals[xs] = np.exp(L["slope"] * xs + L["icpt"])
            add(vals, color=color, linestyle="--", width=1.2)

    # pivots at their exact prices
    for idxs, col, mk, src in ((out["hi"], "tab:red", "v", "High"),
                               (out["lo"], "tab:green", "^", "Low")):
        vals = np.full(n, np.nan)
        vals[idxs] = df[src].to_numpy()[idxs]
        add(vals, type="scatter", marker=mk, markersize=28, color=col)

    # halo around pivots that make up the two nearest levels
    near_ids = [v for v in out["nearest"].values() if v is not None]
    halo = np.full(n, np.nan)
    for lid in near_ids:
        for idx, price, _ in out["levels"].loc[lid, "members"]:
            halo[idx] = price
    add(halo, type="scatter", marker="o", markersize=110, color="black", alpha=0.22)

    # level bands (shaded) + centre lines
    lv = out["levels"]
    lo_b, hi_b = view["Low"].min(), view["High"].max()
    lv = lv[(lv.price > lo_b) & (lv.price < hi_b)]
    kw = {}
    if len(lv):
        fills, centres, colors = [], [], []
        min_w = 0.15 * out["atr"]
        for lid, row in lv.iterrows():
            if row.role == "support" or (row.role == "both" and row.price < close):
                col = "tab:green"
            else:
                col = "tab:red"
            mid = (row.band_hi + row.band_lo) / 2
            half = max(row.band_hi - row.band_lo, min_w) / 2
            is_hi = bool(row.high_signal)
            alpha = 0.30 if is_hi else (0.20 if lid in near_ids else 0.08)
            fills.append(dict(y1=np.full(len(view), mid + half), y2=np.full(len(view), mid - half),
                              alpha=alpha, color=col))
            centres.append(row.price)
            colors.append(col)
        kw["fill_between"] = fills
        kw["hlines"] = dict(hlines=centres, colors=colors, linestyle=":", linewidths=0.8)

    m = out["metrics"]
    fig, axes = mpf.plot(view, type="candle", style="yahoo", addplot=aps, volume=False,
                         title=f"{ticker}  ({m['channel_state']}, {m['ma_regime']}, {m['vol_bucket']} vol)",
                         figsize=(13, 7), returnfig=True, **kw)
    ax = axes[0]
    for lid, row in lv.iterrows():
        clean_str = f"{row.clean_touch_ratio:.2f}" if pd.notna(row.clean_touch_ratio) else "n/a"
        txt = (f"{int(row.touches)}x {row['mix']} | clean {clean_str}"
               + (" | FLIP" if bool(row.is_flipped) else "")
               + (" [HIGH]" if bool(row.high_signal) else ""))
        emphasize = (lid in near_ids) or bool(row.high_signal)
        ax.text(1, row.price, txt, fontsize=7 if emphasize else 6, va="bottom", ha="left",
                fontweight="bold" if emphasize else "normal", alpha=1.0 if emphasize else 0.72,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=1))
    fig.savefig(path, dpi=130)
    import matplotlib.pyplot as plt
    plt.close(fig)


# ------------------------------------------------------------------------ CLI
def main():
    d_mode = Params().level_mode
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--period", default="2y")
    ap.add_argument("--out", default="chart_output")
    ap.add_argument("--no-chart", action="store_true")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--demo-seed", type=int, default=7)
    ap.add_argument("--bars", type=int, default=200,
                    help="bars shown on the chart (0 = full history, so every pivot behind a level is visible)")
    ap.add_argument("--level-mode", choices=["mixed", "split"], default=d_mode,
                    help="mixed: highs+lows pooled into levels; split: support from lows only, resistance from highs only")
    ap.add_argument("--crosscheck", action="store_true", help="compare with trendln")
    d = Params()
    for f in ("pivot_atr", "cluster_atr", "breakout_atr"):
        ap.add_argument(f"--{f.replace('_', '-')}", type=float, default=getattr(d, f))
    ap.add_argument("--trend-lookback", type=int, default=d.trend_lookback)
    ap.add_argument("--n-pivots-trend", type=int, default=d.n_pivots_trend)
    ap.add_argument("--recency-halflife", type=int, default=d.recency_halflife,
                    help="exponential decay half-life in bars for level center (0 = equal weights)")
    ap.add_argument("--no-envelope", action="store_true")
    a = ap.parse_args()

    p = Params(pivot_atr=a.pivot_atr, cluster_atr=a.cluster_atr, breakout_atr=a.breakout_atr,
               trend_lookback=a.trend_lookback, n_pivots_trend=a.n_pivots_trend,
               recency_halflife=a.recency_halflife,
               envelope=not a.no_envelope, level_mode=a.level_mode)
    tickers = ["DEMO"] if a.demo else [t.upper() for t in a.tickers]
    if not tickers:
        ap.error("give at least one ticker or use --demo")
    os.makedirs(a.out, exist_ok=True)

    rows, member_frames, level_frames = [], [], []
    for t in tickers:
        try:
            df = demo_prices(a.demo_seed) if a.demo else load_prices(t, a.period)
            out = analyze(df, p)
            rows.append({"ticker": t, **out["metrics"]})
            mt = members_table(df, out, t)
            member_frames.append(mt)
            if len(mt):
                near = mt[mt.nearest != ""]
                print(f"\n{t}: pivots behind the nearest levels")
                print(near[["nearest", "level_price", "member_date", "member_price", "kind",
                            "off_level_atr", "rel_vol", "reaction_atr"]].to_string(index=False))
            lt = out["levels"].drop(columns=["members"]).copy()
            if len(lt):
                nmap = {v: k for k, v in out["nearest"].items() if v is not None}
                lt.insert(0, "nearest", [nmap.get(i, "") for i in lt.index])
                lt.insert(0, "ticker", t)
                lt["last_touch"] = [df.index[int(i)].date() for i in lt["last_idx"]]
                level_frames.append(lt)
                cols = ["nearest", "price", "band_lo", "band_hi", "mix",
                        "violation_count", "clean_touch_ratio", "is_flipped", "high_signal",
                        "vol_share_pct", "vol_per_atr_pct", "avg_rel_vol", "avg_reaction_atr", "last_touch"]
                print(f"\n{t}: all levels (top = highest price)")
                print(lt[cols].sort_values("price", ascending=False).round(2).to_string(index=False))
            if not a.no_chart:
                path = os.path.join(a.out, f"{t}.png")
                plot(df, out, path, t, bars=a.bars or len(df))
            if a.crosscheck:
                print(t, "-", crosscheck_trendln(df))
        except Exception as e:
            print(f"{t}: skipped ({type(e).__name__}: {e})")

    if rows:
        table = pd.DataFrame(rows).set_index("ticker")
        csv = os.path.join(a.out, "chart_metrics.csv")
        table.to_csv(csv)
        with pd.option_context("display.width", 250, "display.max_columns", None):
            print(table.T if len(table) == 1 else table)
        if member_frames:
            mcsv = os.path.join(a.out, "level_members.csv")
            pd.concat(member_frames).to_csv(mcsv, index=False)
            print(f"\nSaved level members to {mcsv}")
        if level_frames:
            lcsv = os.path.join(a.out, "levels.csv")
            pd.concat(level_frames).to_csv(lcsv, index=False)
            print(f"Saved levels (with strength measures) to {lcsv}")
        print(f"Saved metrics to {csv}" + ("" if a.no_chart else f" and charts to {a.out}/"))


if __name__ == "__main__":
    main()
