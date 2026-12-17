"""Backtest of 5 crypto scalping strategies on 5m and 15m Binance USDT-M futures, long and short.

  1 VWAP pullback      trend = close vs EMA200; pullback touches session (UTC day) VWAP and closes back
                       across it with the trend, candle in trend direction, volume > 1.2 x SMA20.
                       Stop 1.5 x ATR14, target 2R. Market entry.
  2 Sweep + FVG        a candle sweeps the prior 15-bar low/high, the next candle is a displacement
                       candle that leaves a 3-candle FVG (low > high[2] / high < low[2]). Limit order at
                       the FVG edge (low / high of the 3rd candle), valid 10 bars. Stop beyond the sweep
                       wick + 0.2 x ATR, target 2.5R.
  3 EMA pullback + 1H  1H close vs 1H EMA50 (finished 1H candles only), EMA8 vs EMA21, the candle's low
                       (high) dips to the EMA8 and it closes back beyond EMA8 in the trend direction,
                       RSI14 in 45-65 (35-55). Stop at the 5-bar swing low/high, at most 1.5 x ATR away.
                       Target 2R, stop to breakeven at 1R.
  4 Squeeze breakout   BB(20, 2) width in its lowest 20% of the last 50 bars on the previous candle,
                       close beyond the prior 15-bar Donchian, volume >= 1.8 x SMA20, ADX14 > 20 and rising.
                       Stop at the range midpoint (at most 2 x ATR), target 2.5R, trailing stop 1R behind
                       the best price once 1.5R is reached.
  5 S/R bounce         ADX14 < 22. Levels = last 3 confirmed pivot lows / highs (10, 10). Wick within
                       0.3 x ATR of a level, bullish (bearish) pin bar (wick >= 2 x body) or engulfing
                       candle, RSI7 < 35 (> 65). Stop 0.5 x ATR beyond the wick, target 1.5R.

Entries fill at the next candle's open (as in TradingView), limit orders at the limit price or a
better open. Stop is checked before target inside a candle. Trades close after 24h at the latest.
Two cost levels per strategy:
  "as specified": the fee from the request per side, no slippage
                  (1, 3, 4: 0.05% -> 0.10% round trip; 2, 5: 0.02% -> 0.04% round trip)
  "realistic":    0.05% taker fee + 0.05% slippage per side = 0.20% round trip (stops and most
                  exits are market orders even when the entry is a limit order)
plus funding while a trade is open. 1% risk per trade, max 5 open, one per coin.
Coins: 5m = the 10 majors with 5m data; 15m = all 49 coins. Dec 2024 - Dec 2026.

    python backtest/scalp5_test.py           # 5m and 15m
    python backtest/scalp5_test.py 1h        # any timeframes (1h = all 49 coins)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import backtest.monthly4_test as m4  # noqa: E402
from strategy.popular import atr, ema, rma, rsi  # noqa: E402

MAJORS = "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI".split()
BAR_H = {"5m": 5 / 60, "15m": 0.25, "1h": 1.0}
SPEC_COST = {"1 VWAP pullback": 0.001, "2 Sweep + FVG": 0.0004, "3 EMA pullback + 1H": 0.001,
             "4 Squeeze breakout": 0.001, "5 S/R bounce": 0.0004}
REAL_COST = 0.002
MAX_HOURS = 24


# ------------------------------------------------------------------ indicators
def adx(df, n=14):
    h, l, c = df.high, df.low, df.close
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_ = rma(tr, n)
    pdi = 100 * rma(pd.Series(pdm, index=df.index), n) / atr_
    ndi = 100 * rma(pd.Series(ndm, index=df.index), n) / atr_
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    return rma(dx, n)


def session_vwap(df):
    tp = (df.high + df.low + df.close) / 3
    day = df.index.floor("D")
    pv = (tp * df.volume).groupby(day).cumsum()
    v = df.volume.groupby(day).cumsum()
    return pv / v


# ------------------------------------------------------------------ signals
# Each strategy returns a dict of arrays, all length n, describing a signal on bar i:
#   dir (+1/-1/0), stop (absolute stop price, or nan), dist (stop distance if stop is nan),
#   limit (limit price or nan = market at next open), rr, be (R to move stop to breakeven, nan = off),
#   trail_at (R to start trailing, nan = off), trail (trail distance in R)
def base(n):
    return dict(dir=np.zeros(n, int), stop=np.full(n, np.nan), dist=np.full(n, np.nan),
                limit=np.full(n, np.nan), rr=np.full(n, np.nan), be=np.full(n, np.nan),
                trail_at=np.full(n, np.nan), trail=np.full(n, np.nan))


def s1_vwap(df):
    n = len(df)
    s = base(n)
    vw, e200, a = session_vwap(df), ema(df.close, 200), atr(df, 14)
    vol_ok = df.volume > 1.2 * df.volume.rolling(20).mean()
    o, c, h, l = df.open, df.close, df.high, df.low
    lo = (c > e200) & (l <= vw) & (c > vw) & (c > o) & vol_ok
    sh = (c < e200) & (h >= vw) & (c < vw) & (c < o) & vol_ok
    s["dir"] = np.where(lo, 1, np.where(sh, -1, 0))
    s["dist"] = (1.5 * a).to_numpy()
    s["rr"][:] = 2.0
    return s


def s2_fvg(df, look=15):
    n = len(df)
    s = base(n)
    a = atr(df, 14).to_numpy()
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    prior_low = df.low.shift().rolling(look).min().to_numpy()
    prior_high = df.high.shift().rolling(look).max().to_numpy()
    for i in range(look + 3, n):
        # candles: i-2 (sweep), i-1 (displacement), i (third candle)
        if l[i] > h[i - 2] and c[i - 1] > o[i - 1]:
            j = i - 2 if l[i - 2] < prior_low[i - 2] else (i - 1 if l[i - 1] < prior_low[i - 1] else -1)
            if j >= 0:
                sweep = min(l[i - 2], l[i - 1])
                s["dir"][i], s["limit"][i], s["stop"][i] = 1, l[i], sweep - 0.2 * a[i]
        if h[i] < l[i - 2] and c[i - 1] < o[i - 1]:
            j = i - 2 if h[i - 2] > prior_high[i - 2] else (i - 1 if h[i - 1] > prior_high[i - 1] else -1)
            if j >= 0:
                sweep = max(h[i - 2], h[i - 1])
                s["dir"][i], s["limit"][i], s["stop"][i] = -1, h[i], sweep + 0.2 * a[i]
    s["rr"][:] = 2.5
    return s


def s3_ema(df):
    n = len(df)
    s = base(n)
    e8, e21, r, a = ema(df.close, 8), ema(df.close, 21), rsi(df.close, 14), atr(df, 14)
    h1 = df.close.resample("1h").last().dropna()
    h1_trend = np.sign(h1 - ema(h1, 50))
    h1_trend.index = h1_trend.index + pd.Timedelta(hours=1)     # usable once the hour has closed
    trend = h1_trend.reindex(df.index, method="ffill").fillna(0).to_numpy()
    o, c, h, l = df.open, df.close, df.high, df.low
    lo = (trend > 0) & (e8 > e21) & (l <= e8) & (c > e8) & (c > o) & r.between(45, 65)
    sh = (trend < 0) & (e8 < e21) & (h >= e8) & (c < e8) & (c < o) & r.between(35, 55)
    s["dir"] = np.where(lo, 1, np.where(sh, -1, 0))
    swing_lo, swing_hi = df.low.rolling(5).min(), df.high.rolling(5).max()
    # stop at the swing, but no further than 1.5 x ATR from the close
    s["stop"] = np.where(lo, np.maximum(swing_lo, c - 1.5 * a), np.where(sh, np.minimum(swing_hi, c + 1.5 * a), np.nan))
    s["rr"][:] = 2.0
    s["be"][:] = 1.0
    return s


def s4_squeeze(df):
    n = len(df)
    s = base(n)
    basis = df.close.rolling(20).mean()
    sd = df.close.rolling(20).std(ddof=0)
    bbw = (4 * sd) / basis
    rank = bbw.rolling(50).apply(lambda x: (x[:-1] < x[-1]).mean() * 100, raw=True)
    squeezed = (rank <= 20).shift().fillna(False)
    dh, dl = df.high.shift().rolling(15).max(), df.low.shift().rolling(15).min()
    mid = (dh + dl) / 2
    vol_ok = df.volume >= 1.8 * df.volume.rolling(20).mean()
    ad = adx(df, 14)
    adx_ok = (ad > 20) & (ad > ad.shift())
    a, c = atr(df, 14), df.close
    lo = squeezed & (c > dh) & vol_ok & adx_ok
    sh = squeezed & (c < dl) & vol_ok & adx_ok
    s["dir"] = np.where(lo, 1, np.where(sh, -1, 0))
    s["stop"] = np.where(lo, np.maximum(mid, c - 2 * a), np.where(sh, np.minimum(mid, c + 2 * a), np.nan))
    s["rr"][:] = 2.5
    s["trail_at"][:] = 1.5
    s["trail"][:] = 1.0
    return s


def s5_sr(df, k=10):
    n = len(df)
    s = base(n)
    a = atr(df, 14).to_numpy()
    ad = adx(df, 14).to_numpy()
    r7 = rsi(df.close, 7).to_numpy()
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    sup, res = [], []
    for i in range(2 * k + 1, n):
        p = i - k                                   # pivot candle, confirmed k bars later
        if l[p] == l[p - k:p + k + 1].min():
            sup = (sup + [l[p]])[-3:]
        if h[p] == h[p - k:p + k + 1].max():
            res = (res + [h[p]])[-3:]
        if not (ad[i] < 22) or not np.isfinite(a[i]):
            continue
        body = abs(c[i] - o[i])
        lower, upper = min(o[i], c[i]) - l[i], h[i] - max(o[i], c[i])
        bull = (lower >= 2 * body and c[i] >= o[i]) or \
               (c[i] > o[i] and c[i - 1] < o[i - 1] and c[i] >= o[i - 1] and o[i] <= c[i - 1])
        bear = (upper >= 2 * body and c[i] <= o[i]) or \
               (c[i] < o[i] and c[i - 1] > o[i - 1] and c[i] <= o[i - 1] and o[i] >= c[i - 1])
        if bull and r7[i] < 35 and any(abs(l[i] - lv) <= 0.3 * a[i] for lv in sup):
            s["dir"][i], s["stop"][i] = 1, l[i] - 0.5 * a[i]
        elif bear and r7[i] > 65 and any(abs(h[i] - lv) <= 0.3 * a[i] for lv in res):
            s["dir"][i], s["stop"][i] = -1, h[i] + 0.5 * a[i]
    s["rr"][:] = 1.5
    return s


STRATS = {"1 VWAP pullback": s1_vwap, "2 Sweep + FVG": s2_fvg, "3 EMA pullback + 1H": s3_ema,
          "4 Squeeze breakout": s4_squeeze, "5 S/R bounce": s5_sr}


# ------------------------------------------------------------------ simulator
def simulate(df, s, costs, bar_h):
    """Returns {cost: [(t_in, t_out, R, dir)]}; the path is the same for every cost level."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    fund = df["funding"].to_numpy() * bar_h / 8.0
    idx, n, max_bars = df.index, len(df), int(MAX_HOURS / bar_h)
    out = {k: [] for k in costs}
    i = 0
    while i < n - 2:
        d = s["dir"][i]
        if d == 0:
            i += 1
            continue
        # ---- entry
        if np.isfinite(s["limit"][i]):
            lim, ei = s["limit"][i], None
            for j in range(i + 1, min(i + 11, n)):
                if (d == 1 and l[j] <= lim) or (d == -1 and h[j] >= lim):
                    ei, entry = j, (min(o[j], lim) if d == 1 else max(o[j], lim))
                    break
            if ei is None:
                i += 1
                continue
        else:
            ei, entry = i + 1, o[i + 1]
        stop = s["stop"][i] if np.isfinite(s["stop"][i]) else entry - d * s["dist"][i]
        risk = d * (entry - stop)
        if not np.isfinite(risk) or risk <= 0:
            i += 1
            continue
        target = entry + d * s["rr"][i] * risk
        be, tr_at, tr = s["be"][i], s["trail_at"][i], s["trail"][i]
        best = entry
        # ---- manage, from the entry candle on (stop first, then target)
        px = None
        for j in range(ei, min(ei + max_bars, n - 1)):
            if (d == 1 and l[j] <= stop) or (d == -1 and h[j] >= stop):
                px = min(o[j], stop) if d == 1 else max(o[j], stop)
                if j == ei and np.isfinite(s["limit"][i]):
                    px = stop                               # limit fill and stop in the same candle
                break
            if (d == 1 and h[j] >= target) or (d == -1 and l[j] <= target):
                px = max(o[j], target) if d == 1 else min(o[j], target)
                break
            # end-of-candle updates for the next candle
            best = max(best, h[j]) if d == 1 else min(best, l[j])
            gain = d * (best - entry) / risk
            if np.isfinite(be) and gain >= be:
                stop = max(stop, entry) if d == 1 else min(stop, entry)
            if np.isfinite(tr_at) and gain >= tr_at:
                ts = best - d * tr * risk
                stop = max(stop, ts) if d == 1 else min(stop, ts)
        if px is None:
            j = min(ei + max_bars, n - 1)
            px = o[j]
        paid = fund[ei:j + 1].sum() * d
        for k, cost in costs.items():
            R = (d * (px - entry) - cost * entry - paid * entry) / risk
            out[k].append((idx[ei], idx[j], R, d))
        i = j + 1                                           # one position per coin at a time
    return out


def run_one(job):
    name, tf, coin = job
    df = m4.load(coin, tf)
    if len(df) < 5000:
        return job, None
    sig = STRATS[name](df)
    costs = {"as specified": SPEC_COST[name], "realistic": REAL_COST}
    return job, simulate(df, sig, costs, BAR_H[tf])


def main():
    tfs = sys.argv[1:] or ["5m", "15m"]
    universes = {tf: ([f"{c}USDT" for c in MAJORS] if tf == "5m" else list(m4.coins(tf))) for tf in tfs}
    jobs = [(s, tf, c) for s in STRATS for tf, cs in universes.items() for c in cs
            if (m4.FUT_DIR / f"{c}_{tf}_730d.csv").exists()]
    print(f"Running {len(jobs)} coin backtests ...", flush=True)
    res = {}
    with ProcessPoolExecutor() as pool:
        for job, out in pool.map(run_one, jobs, chunksize=1):
            if out:
                res[job] = out

    head = (f"{'Strategy':<22}{'TF':<5}{'Costs':<14}{'Trades':>7}{'Win%':>6}{'AvgR':>7}{'Y1 ret':>9}{'Y2 ret':>9}"
            f"{'MaxDD':>8}{'+months':>9}{'Worst':>8}")
    print(head)
    rows, months = [], {}
    for s in STRATS:
        for tf in universes:
            for cost in ("as specified", "realistic"):
                trades = [(c,) + t for (s2, tf2, c), out in res.items() if s2 == s and tf2 == tf for t in out[cost]]
                if not trades:
                    continue
                tr = m4.portfolio(trades)
                mo = m4.monthly(tr)
                st = m4.summary(tr, mo)
                avgR = tr.R.mean() if len(tr) else 0
                rows.append(dict(strategy=s, tf=tf, costs=cost, avgR=avgR, **st))
                months[f"{s[:2]}{tf} {cost[:4]}"] = mo
                print(f"{s:<22}{tf:<5}{cost:<14}{st['trades']:>7}{st['win']:>6.1f}{avgR:>+7.3f}{st['y1']:>+9.1f}"
                      f"{st['y2']:>+9.1f}{st['dd']:>8.1f}{st['pos_months']:>5}/{st['months']:<3}{st['worst']:>+8.1f}")
    out = Path(__file__).parent
    tag = "" if tfs == ["5m", "15m"] else "_" + "_".join(tfs)
    pd.DataFrame(rows).to_csv(out / f"scalp5_results{tag}.csv", index=False)
    t = pd.DataFrame(months).fillna(0).round(1)
    t.index = t.index.strftime("%Y-%m")
    t.to_csv(out / f"scalp5_by_month{tag}.csv")


if __name__ == "__main__":
    main()
