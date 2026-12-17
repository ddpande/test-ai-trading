"""Backtest of the "Sweep -> IFVG -> trendline break" model (ICT style) on Binance XAU/USDT.

Rules, made precise (the video gives no numbers):
  1. Reference range: high / low of the hours before the trading window (New York time).
       ny     : range 18:00 (prev day) - 09:30, trade window 09:30 - 11:30, flat at 16:00
       london : range 18:00 (prev day) - 03:00, trade window 03:00 - 05:00, flat at 11:30
  2. Sweep: price trades above the range high (-> short setup) or below the range low (-> long setup).
     The most extreme price since the sweep is the stop anchor.
  3. IFVG: a fair value gap that formed in the sweep's direction during the last FVG_LOOK bars
     (bullish gap: low[i] > high[i-2]) is closed through the other way (close < bottom of the gap).
  4. Trendline break: the same close is also below the lowest low of the previous BRK bars
     (minor structure break). Mirror rules for longs.
  Entry at the next open. Stop = sweep extreme + 0.1 ATR. Target = RR x stop distance.
  One trade per day. Close at the "flat" time if neither stop nor target was hit.

Costs: 0.2% round trip (market orders) and 0.04% (limit orders). Result in R (1 R = 1% of account).
Data: Binance XAUUSDT perpetual, Dec 2025 - Dec 2026. Half 1 (to Jun 15 2026) / Half 2 (after).

    python backtest/sweep_ifvg_test.py
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from strategy.popular import atr  # noqa: E402

SESSIONS = {  # (range start, window start, window end, flat) in New York minutes of day
    "ny": (18 * 60, 9 * 60 + 30, 11 * 60 + 30, 16 * 60),
    "london": (18 * 60, 3 * 60, 5 * 60, 11 * 60 + 30),
}
TFS = {"5m": "data/futures/XAUUSDT_5m_375d.csv", "15m": "data/futures/XAUUSDT_15m_375d.csv"}
RRS = [1.0, 2.0, 3.0]
FVG_LOOK = [10, 20]
BRK = 3
COSTS = {"0.2%": 0.002, "0.04%": 0.0004}
MIN_STOP = 0.001                       # skip setups with a stop closer than 0.1% of price
H_SPLIT = pd.Timestamp("2026-06-15", tz="UTC")
OUT = ROOT / "backtest" / "sweep_ifvg_results.csv"


def load(path):
    df = pd.read_csv(ROOT / path, index_col="datetime", parse_dates=True)
    df.index = df.index.tz_localize("UTC")
    return df


def simulate(df, session, rr, fvg_look, cost):
    r0, w0, w1, flat = SESSIONS[session]
    ny = df.index.tz_convert("America/New_York")
    mins = ny.hour * 60 + ny.minute
    # trading day: starts at 18:00 NY (like the futures day)
    day = (ny + pd.Timedelta(minutes=(24 * 60 - r0))).normalize()
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df, 14).to_numpy()
    bull_gap = np.r_[False, False, l[2:] > h[:-2]]          # gap between bar i-2 high and bar i low
    bear_gap = np.r_[False, False, h[2:] < l[:-2]]
    gap_bot = np.r_[np.nan, np.nan, h[:-2]]                  # bullish gap bottom = high[i-2]
    gap_top = np.r_[np.nan, np.nan, l[:-2]]                  # bearish gap top    = low[i-2]
    trades = []
    days = pd.Series(np.arange(len(df)), index=day)
    for d, idx in days.groupby(level=0):
        ii = idx.to_numpy()
        m = mins[ii]
        # minutes since 18:00, so the range part comes first
        rel = (m - r0) % (24 * 60)
        pre = ii[rel < (w0 - r0) % (24 * 60)]
        win = ii[(rel >= (w0 - r0) % (24 * 60)) & (rel < (w1 - r0) % (24 * 60))]
        if len(pre) < 10 or len(win) < 3:
            continue
        hi, lo = h[pre].max(), l[pre].min()
        flat_rel = (flat - r0) % (24 * 60)
        swept_hi = swept_lo = None
        for i in win:
            if i + 1 >= len(df):
                break
            if h[i] > hi:
                swept_hi = max(swept_hi or h[i], h[i])
            if l[i] < lo:
                swept_lo = min(swept_lo or l[i], l[i])
            k0 = max(i - fvg_look, 2)
            side = 0
            if swept_hi is not None:      # short: a bullish gap gets closed through to the downside
                gaps = [j for j in range(k0, i) if bull_gap[j]]
                if gaps and any(c[i] < gap_bot[j] for j in gaps) and c[i] < l[i - BRK:i].min():
                    side, anchor = -1, swept_hi
            if not side and swept_lo is not None:
                gaps = [j for j in range(k0, i) if bear_gap[j]]
                if gaps and any(c[i] > gap_top[j] for j in gaps) and c[i] > h[i - BRK:i].max():
                    side, anchor = 1, swept_lo
            if not side:
                continue
            entry = o[i + 1]
            stop = anchor - side * 0.1 * a[i]
            dist = side * (entry - stop)
            if not np.isfinite(dist) or dist < MIN_STOP * entry:
                continue
            target = entry + side * rr * dist
            exit_px = None
            j = i + 1
            while j < len(df) and day[j] == d and ((mins[j] - r0) % (24 * 60)) < flat_rel:
                if side == 1:
                    if o[j] <= stop: exit_px = o[j]
                    elif l[j] <= stop: exit_px = stop
                    elif o[j] >= target: exit_px = o[j]
                    elif h[j] >= target: exit_px = target
                else:
                    if o[j] >= stop: exit_px = o[j]
                    elif h[j] >= stop: exit_px = stop
                    elif o[j] <= target: exit_px = o[j]
                    elif l[j] <= target: exit_px = target
                if exit_px is not None:
                    break
                j += 1
            if exit_px is None:
                j = min(j, len(df)) - 1
                exit_px = c[j]
            R = side * (exit_px - entry) / dist - cost * entry / dist
            trades.append((df.index[i + 1], side, R))
            break                                         # one trade per day
    return pd.DataFrame(trades, columns=["t", "side", "R"])


def stats(t):
    if t.empty:
        return dict(trades=0, win=np.nan, ret=0.0, dd=0.0, pf=np.nan)
    eq = t.R.cumsum()
    g, b = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    return dict(trades=len(t), win=100 * (t.R > 0).mean(), ret=t.R.sum(),
                dd=(eq.cummax().clip(lower=0) - eq).max(), pf=g / b if b else np.inf)


def main():
    data = {tf: load(p) for tf, p in TFS.items()}
    rows = []
    for tf, sess, rr, fl, cname in itertools.product(TFS, SESSIONS, RRS, FVG_LOOK, COSTS):
        t = simulate(data[tf], sess, rr, fl, COSTS[cname])
        s1, s2 = stats(t[t.t < H_SPLIT]), stats(t[t.t >= H_SPLIT])
        sa = stats(t)
        rows.append(dict(tf=tf, session=sess, rr=rr, fvg_look=fl, cost=cname,
                         **{f"{k}1": v for k, v in s1.items()}, **{f"{k}2": v for k, v in s2.items()},
                         **{f"{k}_all": v for k, v in sa.items()}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    cols = ["tf", "session", "rr", "fvg_look", "cost", "trades1", "win1", "ret1", "trades2", "win2", "ret2",
            "win_all", "ret_all", "dd_all", "pf_all"]
    print("Sweep -> IFVG -> break on Binance XAU/USDT. Returns in % of account at 1% risk.\n"
          "H1 = Dec 2025 - Jun 2026, H2 = Jun - Dec 2026.\n")
    print(res[cols].round(2).to_string(index=False))
    both = res[(res.ret1 > 0) & (res.ret2 > 0)]
    print(f"\nProfitable in both halves: {len(both)} of {len(res)} "
          f"({(both.cost == '0.2%').sum()} at 0.2% costs, {(both.cost == '0.04%').sum()} at 0.04%)")
    print(f"Highest win rate (full year): {res.win_all.max():.1f}%")


if __name__ == "__main__":
    main()
