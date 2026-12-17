"""1h Supertrend direction + 15m pullback entry with limit orders - the "make 15m work" test.

Rules (fixed before running, not tuned):
  Direction  Supertrend(14, 3.5) on 1h candles built from the 15m data. Only finished 1h candles
             are used: the trend of hour H is known from H+1h on.
  Setup      15m candle in the trend direction's pullback: LONG when the 1h trend is up and a 15m
             candle's low touches EMA21 (15m) and it closes back above EMA21. Mirror for SHORT.
  Entry      post-only LIMIT order at the signal candle's close, valid 4 candles (1h). It only
             fills if price trades THROUGH the limit (low < limit for a buy), so touches that would
             leave a maker order unfilled count as missed.
  Stop       beyond the lowest low / highest high of the last 8 candles, plus 0.1 x ATR14 (15m).
  Size filter  skip the trade if the stop is closer than K x the worst-case round-trip cost
             (K = 0 off, 6, 10).
  Exit A "flip"  hold until the 1h Supertrend turns against the trade (market order at the next
                 15m open), or the stop. 7 days at the latest.
  Exit B "3R"    take-profit LIMIT at 3R, or the stop, or the 1h flip. 7 days at the latest.

Costs per side:
  "maker entries"  entry 0.02% (limit), take-profit 0.02% (limit),
                   stop / flip / time exits 0.05% taker + 0.05% slippage
  "all taker"      every fill 0.05% + 0.05% slippage (as if the limit were a market order)
plus funding while a trade is open. 1% risk, max 5 open, one per coin. All 49 coins, Dec 2024 - Dec 2026.
Baseline for comparison: plain 1h Supertrend 14/3.5 (flip in, flip out, 2 x ATR stop).

    python backtest/st_pullback_test.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import backtest.monthly4_test as m4  # noqa: E402
from strategy.popular import atr, ema, supertrend  # noqa: E402

MAKER, TAKER = 0.0002, 0.001            # per side; taker includes 0.05% slippage
WORST_RT = MAKER + TAKER                # maker in, market stop out
FEES = {"maker entries": dict(entry=MAKER, tp=MAKER, mkt=TAKER),
        "all taker":     dict(entry=TAKER, tp=TAKER, mkt=TAKER)}
VARIANTS = [(exit_, k) for exit_ in ("flip", "3R") for k in (0, 6, 10)]
BAR_H, MAX_HOURS, LIMIT_BARS, SWING = 0.25, 168, 4, 8


def trend_1h(df15):
    h1 = m4.resample(df15, "1h")
    up, dn, _, _ = supertrend(h1, 14, 3.5)
    flips = (up.astype(int) - dn.astype(int)).replace(0, np.nan).ffill().fillna(0)
    flips.index = flips.index + pd.Timedelta(hours=1)       # known once the hour has closed
    return flips.reindex(df15.index, method="ffill").fillna(0).to_numpy()


def simulate(df, trend, exit_, k):
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    e21 = ema(df.close, 21).to_numpy()
    a = atr(df, 14).to_numpy()
    lo_sw = df.low.rolling(SWING).min().to_numpy()
    hi_sw = df.high.rolling(SWING).max().to_numpy()
    fund = df["funding"].to_numpy() * BAR_H / 8.0
    idx, n, max_bars = df.index, len(df), int(MAX_HOURS / BAR_H)
    out = {f: [] for f in FEES}
    i = 250
    while i < n - 2:
        d = int(trend[i])
        sig = (d == 1 and l[i] <= e21[i] < c[i]) or (d == -1 and h[i] >= e21[i] > c[i])
        if not sig or not np.isfinite(a[i]):
            i += 1
            continue
        lim = c[i]
        stop = lo_sw[i] - 0.1 * a[i] if d == 1 else hi_sw[i] + 0.1 * a[i]
        risk = d * (lim - stop)
        if risk <= 0 or risk / lim < k * WORST_RT:
            i += 1
            continue
        # ---- limit fill: price must trade through the limit, trend must still agree
        ei = None
        for j in range(i + 1, min(i + 1 + LIMIT_BARS, n - 1)):
            if trend[j] != d:
                break
            if (d == 1 and l[j] < lim) or (d == -1 and h[j] > lim):
                ei = j
                break
        if ei is None:
            i += 1
            continue
        entry = min(o[ei], lim) if d == 1 else max(o[ei], lim)
        risk = d * (entry - stop)
        if risk <= 0:
            i = ei + 1
            continue
        target = entry + d * 3.0 * risk if exit_ == "3R" else None
        kind, px = None, None
        for j in range(ei, min(ei + max_bars, n - 1)):
            if (d == 1 and l[j] <= stop) or (d == -1 and h[j] >= stop):
                kind, px = "mkt", (stop if j == ei else (min(o[j], stop) if d == 1 else max(o[j], stop)))
                break
            if target is not None and ((d == 1 and h[j] > target) or (d == -1 and l[j] < target)):
                kind, px = "tp", target                    # limit TP: price must trade through it
                break
            if trend[j] == -d:                               # 1h flipped against: exit next open
                j += 1
                kind, px = "mkt", o[j]
                break
        if kind is None:
            j = min(ei + max_bars, n - 1)
            kind, px = "mkt", o[j]
        paid = fund[ei:j + 1].sum() * d
        for f, fee in FEES.items():
            cost = (fee["entry"] + fee[kind]) * entry
            out[f].append((idx[ei], idx[j], (d * (px - entry) - cost - paid * entry) / risk, d))
        i = j + 1
    return out


def baseline(df15):
    df = m4.resample(df15, "1h")
    le, se, lx, sx = (s.fillna(False).to_numpy() for s in supertrend(df, 14, 3.5))
    res = {}
    for f, fee in FEES.items():
        m4.COST = 2 * (fee["entry"] if f == "maker entries" else TAKER)
        res[f] = m4.simulate(df, le, se, lx, sx, 2.0 * atr(df, 14).to_numpy(), 1.0, 168)
    return res


def run_one(coin):
    df = m4.load(coin, "15m")
    if len(df) < 8000:
        return coin, None
    tr = trend_1h(df)
    res = {v: simulate(df, tr, *v) for v in VARIANTS}
    res["baseline"] = baseline(df)
    return coin, res


def main():
    coins = list(m4.coins("15m"))
    print(f"Running {len(coins)} coins ...", flush=True)
    allres = {}
    with ProcessPoolExecutor() as pool:
        for coin, res in pool.map(run_one, coins):
            if res:
                allres[coin] = res
    print(f"\n{len(allres)} coins. R summed = % of account at 1% risk; Y1 Dec24-Dec25, Y2 Dec25-Dec26\n")
    print(f"{'Variant':<34}{'Fees':<15}{'Trades':>7}{'Win%':>6}{'AvgR':>7}{'Y1 ret':>8}{'Y2 ret':>8}"
          f"{'MaxDD':>7}{'+months':>9}{'Worst':>7}")
    rows, months = [], {}
    keys = [("baseline", "1h Supertrend 14/3.5 (baseline)")] + \
           [(v, f"15m pullback, exit {v[0]}, stop>={v[1]}x cost") for v in VARIANTS]
    for key, label in keys:
        for f in FEES:
            trades = [(c,) + t for c, r in allres.items() for t in r[key][f]]
            tr = m4.portfolio(trades)
            mo = m4.monthly(tr)
            s = m4.summary(tr, mo)
            avgR = tr.R.mean() if len(tr) else 0.0
            rows.append(dict(variant=label, fees=f, avgR=avgR, **s))
            months[f"{label} | {f}"] = mo
            print(f"{label:<34}{f:<15}{s['trades']:>7}{s['win']:>6.1f}{avgR:>+7.3f}{s['y1']:>+8.1f}{s['y2']:>+8.1f}"
                  f"{s['dd']:>7.1f}{s['pos_months']:>5}/{s['months']:<3}{s['worst']:>+7.1f}")
    out = Path(__file__).parent
    pd.DataFrame(rows).to_csv(out / "st_pullback_results.csv", index=False)
    t = pd.DataFrame(months).fillna(0).round(1)
    t.index = t.index.strftime("%Y-%m")
    t.to_csv(out / "st_pullback_by_month.csv")


if __name__ == "__main__":
    main()
