"""Backtest of "EMT - Exhaustion Mean Theory" (9 EMA + VWAP, 5 minute) on Binance XAU/USDT.

Rules from the video, made precise:
  Extension : the candle's extreme is far from VWAP (>= EXT x ATR14) and from the 9 EMA (>= 1 ATR),
              and it is the most extreme price of the last 10 candles  ->  "exhaustion candle".
  Level     : (option) the candle also swept the prior day's high (short) / low (long).
  HTF       : (option) the last closed 1h candle is stretched the same way (close vs its 9 EMA >= 1 ATR1h).
  Entry     : the NEXT candle breaks the exhaustion candle's low (short) / high (long) -> stop order fill.
  Stop      : just past the exhaustion candle's wick + BUF x ATR.
  Target    : back to VWAP (the live session VWAP). Flat at the session end if neither was hit.
Sessions (New York time):
  ny  : VWAP anchored at 09:30, trades 09:30-15:30, flat 16:00, prior day = previous 09:30-16:00
  day : VWAP anchored at 18:00 (futures day), trades all day, flat at 17:45
Costs: 0.2% round trip (market orders) and 0.04% (limit orders). Result in R (1 R = 1% of account).
Data: Binance XAUUSDT, Dec 2025 - Dec 2026. Half 1 = to Jun 15 2026, Half 2 = after.

    python backtest/emt_test.py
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
from strategy.popular import atr, ema  # noqa: E402

TFS = {"5m": "data/futures/XAUUSDT_5m_375d.csv", "15m": "data/futures/XAUUSDT_15m_375d.csv"}
SESSIONS = {"ny": (9 * 60 + 30, 15 * 60 + 30, 16 * 60), "day": (18 * 60, 17 * 60 + 30, 17 * 60 + 45)}
EXT = [2.0, 3.0]
LEVEL = [False, True]
BUF = [0.1, 0.5]
HTF = [False, True]
COSTS = {"0.2%": 0.002, "0.04%": 0.0004}
H_SPLIT = pd.Timestamp("2026-06-15", tz="UTC")
OUT = ROOT / "backtest" / "emt_results.csv"


def load(path):
    df = pd.read_csv(ROOT / path, index_col="datetime", parse_dates=True)
    df.index = df.index.tz_localize("UTC")
    return df


def prepare(df, session):
    start, last_entry, flat = SESSIONS[session]
    ny = df.index.tz_convert("America/New_York")
    m = ny.hour * 60 + ny.minute
    rel = (m - start) % (24 * 60)                               # minutes since the session anchor
    sess = (ny - pd.to_timedelta(rel, unit="m")).floor("min")   # session id = its start time
    in_sess = rel < ((flat - start) % (24 * 60) or 24 * 60)
    tp = (df.high + df.low + df.close) / 3
    vol = df.volume.where(in_sess, 0.0)
    vwap = (tp * vol).groupby(sess).cumsum() / vol.groupby(sess).cumsum().replace(0, np.nan)
    out = pd.DataFrame({"vwap": vwap.to_numpy(), "e9": ema(df.close, 9).to_numpy(),
                        "atr": atr(df, 14).to_numpy(), "rel": rel, "in": in_sess,
                        "sess": sess}, index=df.index)
    out["can_enter"] = rel < ((last_entry - start) % (24 * 60) or 24 * 60)
    # prior session high / low (only bars inside the session)
    g = df[in_sess].groupby(sess[in_sess])
    hi, lo = g.high.max(), g.low.min()
    out["pdh"] = pd.Series(sess, index=df.index).map(hi.shift()).to_numpy()
    out["pdl"] = pd.Series(sess, index=df.index).map(lo.shift()).to_numpy()
    # higher time frame: last CLOSED 1h candle stretched vs its 9 EMA
    h1 = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    st = (h1.close - ema(h1.close, 9)) / atr(h1, 14)
    st.index = st.index + pd.Timedelta(hours=1)                 # known only after the hour closes
    out["htf"] = st.reindex(df.index, method="ffill").to_numpy()
    return out


def simulate(df, ind, ext, level, buf, htf, cost):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    vw, e9, a = ind.vwap.to_numpy(), ind.e9.to_numpy(), ind.atr.to_numpy()
    ins, can, sess = ind["in"].to_numpy(), ind.can_enter.to_numpy(), ind.sess.to_numpy()
    pdh, pdl, hs = ind.pdh.to_numpy(), ind.pdl.to_numpy(), ind.htf.to_numpy()
    hh10 = pd.Series(h).rolling(10).max().to_numpy()
    ll10 = pd.Series(l).rolling(10).min().to_numpy()
    trades, i, n = [], 20, len(df)
    while i < n - 2:
        if not (ins[i] and can[i] and np.isfinite(vw[i]) and a[i] > 0):
            i += 1
            continue
        side = 0
        if h[i] - vw[i] >= ext * a[i] and h[i] - e9[i] >= a[i] and h[i] >= hh10[i] \
                and (not level or (np.isfinite(pdh[i]) and h[i] > pdh[i])) and (not htf or hs[i] >= 1):
            side, trig, stop = -1, l[i], h[i] + buf * a[i]
        elif vw[i] - l[i] >= ext * a[i] and e9[i] - l[i] >= a[i] and l[i] <= ll10[i] \
                and (not level or (np.isfinite(pdl[i]) and l[i] < pdl[i])) and (not htf or hs[i] <= -1):
            side, trig, stop = 1, h[i], l[i] - buf * a[i]
        if not side:
            i += 1
            continue
        j = i + 1                                            # the next candle must break the trigger
        if sess[j] != sess[i] or not ins[j]:
            i += 1
            continue
        if side == -1 and l[j] < trig:
            entry = min(o[j], trig)
        elif side == 1 and h[j] > trig:
            entry = max(o[j], trig)
        else:
            i += 1
            continue
        dist = side * (entry - stop)
        if dist <= 0:
            i += 1
            continue
        exit_px, k = None, j
        # on the entry candle only the stop can be judged safely (we don't know the order of moves)
        if (side == -1 and h[j] >= stop) or (side == 1 and l[j] <= stop):
            exit_px = stop
        k = j + 1
        while exit_px is None and k < n and sess[k] == sess[i] and ins[k]:
            tgt = vw[k - 1]                                   # VWAP as known at the previous close
            if side == -1:
                if o[k] >= stop: exit_px = o[k]
                elif h[k] >= stop: exit_px = stop
                elif o[k] <= tgt: exit_px = o[k]
                elif l[k] <= tgt: exit_px = tgt
            else:
                if o[k] <= stop: exit_px = o[k]
                elif l[k] <= stop: exit_px = stop
                elif o[k] >= tgt: exit_px = o[k]
                elif h[k] >= tgt: exit_px = tgt
            if exit_px is None:
                k += 1
        if exit_px is None:
            k -= 1
            exit_px = c[k]
        R = side * (exit_px - entry) / dist - cost * entry / dist
        trades.append((df.index[j], side, R))
        i = k + 1
    return pd.DataFrame(trades, columns=["t", "side", "R"])


def stats(t):
    if t.empty:
        return dict(trades=0, win=np.nan, ret=0.0, dd=0.0, pf=np.nan)
    eq = t.R.cumsum()
    g, b = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    return dict(trades=len(t), win=100 * (t.R > 0).mean(), ret=t.R.sum(),
                dd=(eq.cummax().clip(lower=0) - eq).max(), pf=g / b if b else np.inf)


def main():
    rows = []
    for tf, path in TFS.items():
        df = load(path)
        for sess in SESSIONS:
            ind = prepare(df, sess)
            for ext, lev, buf, htf, cname in itertools.product(EXT, LEVEL, BUF, HTF, COSTS):
                t = simulate(df, ind, ext, lev, buf, htf, COSTS[cname])
                rows.append(dict(tf=tf, session=sess, ext=ext, level=lev, buf=buf, htf=htf, cost=cname,
                                 **{f"{k}1": v for k, v in stats(t[t.t < H_SPLIT]).items()},
                                 **{f"{k}2": v for k, v in stats(t[t.t >= H_SPLIT]).items()},
                                 **{f"{k}_all": v for k, v in stats(t).items()}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    cols = ["tf", "session", "ext", "level", "buf", "htf", "cost", "trades_all", "win_all", "ret_all",
            "dd_all", "pf_all", "ret1", "ret2"]
    print("EMT on Binance XAU/USDT, Dec 2025 - Dec 2026. Returns = % of account at 1% risk.\n")
    for cname in COSTS:
        d = res[res.cost == cname]
        both = d[(d.ret1 > 0) & (d.ret2 > 0) & (d.trades1 >= 20) & (d.trades2 >= 20)]
        print(f"=== costs {cname}: profitable in both halves (>=20 trades each): {len(both)} of {len(d)}; "
              f"win rate range {d.win_all.min():.0f}-{d.win_all.max():.0f}%")
        print(d.sort_values("ret_all", ascending=False)[cols].head(8).round(2).to_string(index=False))
        print()
    print("Video-like setting (5m, ny, ext 2, level on, buffer 0.5, both htf):")
    print(res[(res.tf == "5m") & (res.session == "ny") & (res.ext == 2) & res.level & (res.buf == 0.5)][cols]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
