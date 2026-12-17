"""
Crypto version of the "EMA + VWAP cross" day-trading strategy from a RoboQuant promo video
(originally options on US index futures/ETFs, 3-minute candles).

Rules as shown in the video:
  Long  - price has been above VWAP, a candle WICKS down through VWAP and closes back above
          both VWAP and the EMA  -> buy at the next candle's open.
  Short - mirror image: price below VWAP, a candle wicks up through VWAP and closes back below
          both VWAP and the EMA  -> sell at the next candle's open.
  Exit  - the first candle that CLOSES back through the EMA against the trade; out at the next open.
          Everything is closed at the end of the session.

Settings tested (the video hides most of its 14):
  timeframe  3m (as in the video) and 15m (fewer, bigger moves)
  session    utc - VWAP resets at 00:00 UTC, trade all day
             us  - VWAP anchored at 09:30 New York, trade 09:30-16:00 NY (like the original)
  ema        9 (what the trader says) and 11 (what the RoboQuant backtest used)
  stop       wick - a hard stop at the signal candle's wick;  none - only the EMA exit
  costs      0.20% per round trip (taker fee + slippage, as in all our tests)
             0.04% per round trip (maker fee only, no slippage: a best case)

Sizing: risk 1% of equity on the distance to the signal candle's wick, capped at 3x leverage
per position (tiny 3m stops would otherwise mean huge positions). Max 5 positions at once.
Year 1 (Dec 2024 - Dec 2025) to choose, Year 2 (Dec 2025 - Dec 2026) unseen.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.futures_popular import SPLIT, portfolio, stats  # noqa: E402

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "data" / "futures"
OUT = Path(__file__).resolve().parent / "ema_vwap_results.csv"
RISK, LEV_CAP = 0.01, 3.0
SESSIONS = {"utc": ("UTC", 0, 24 * 60), "us": ("America/New_York", 9 * 60 + 30, 16 * 60)}
NO_ENTRY_LAST_MIN = 15


def load(path, tf):
    df = pd.read_csv(path, index_col="datetime", parse_dates=True)
    df.index = df.index.tz_localize("UTC")
    if tf != "3m":
        df = df.resample(tf.replace("m", "min")).agg({"open": "first", "high": "max", "low": "min",
                                                       "close": "last", "volume": "sum"}).dropna()
    return df


def prepare(df, session, ema_n, bar_min):
    tz, start, end = SESSIONS[session]
    loc = df.index.tz_convert(tz)
    mins = loc.hour * 60 + loc.minute
    inside = (mins >= start) & (mins + bar_min <= end)
    day = pd.Series(loc.date, index=df.index).astype(str).to_numpy()
    sess = np.where(inside, pd.factorize(day)[0], -1)
    tp = (df.high + df.low + df.close) / 3
    pv = (tp * df.volume).where(inside, 0.0)
    vv = df.volume.where(inside, 0.0)
    key = pd.Series(sess, index=df.index)
    vwap = (pv.groupby(key).cumsum() / vv.groupby(key).cumsum().replace(0, np.nan)).to_numpy()
    ema = df.close.ewm(span=ema_n, adjust=False).mean().to_numpy()
    can_enter = inside & (mins + bar_min <= end - NO_ENTRY_LAST_MIN)
    return sess, vwap, ema, can_enter


def simulate(sym, df, tf, session, ema_n, stop_mode, cost):
    bar_min = int(tf.rstrip("m"))
    sess, vwap, ema, can_enter = prepare(df, session, ema_n, bar_min)
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    idx = df.index.tz_convert("UTC").tz_localize(None)
    n = len(df)
    same = np.r_[False, (sess[1:] == sess[:-1]) & (sess[1:] >= 0)]          # bar i continues bar i-1's session
    nxt_same = np.r_[same[1:], False]                                         # bar i+1 is in the same session
    prev_c, prev_v = np.r_[np.nan, c[:-1]], np.r_[np.nan, vwap[:-1]]
    long_sig = same & nxt_same & can_enter & (prev_c > prev_v) & (l <= vwap) & (c > vwap) & (c > ema)
    short_sig = same & nxt_same & can_enter & (prev_c < prev_v) & (h >= vwap) & (c < vwap) & (c < ema)
    sigs = np.flatnonzero(long_sig | short_sig)
    trades, free_from = [], 0
    for i in sigs:
        if i < free_from:
            continue
        d = 1 if long_sig[i] else -1
        j = i + 1
        entry = o[j]
        stop = l[i] if d == 1 else h[i]
        stop_dist = d * (entry - stop)
        if stop_dist <= 0:
            continue
        frac = min(RISK / (stop_dist / entry), LEV_CAP)                      # position size / equity
        exit_px, b = None, j
        while True:
            if stop_mode == "wick":
                if d * (o[b] - stop) <= 0:     exit_px = o[b]; break           # gapped through the stop
                if d * ((l[b] if d == 1 else h[b]) - stop) <= 0: exit_px = stop; break
            last_of_session = (b + 1 >= n) or not same[b + 1]
            if last_of_session:
                exit_px = c[b]; break
            if d * (c[b] - ema[b]) < 0:                                       # closed back through the EMA
                b += 1; exit_px = o[b]; break
            b += 1
        pnl = frac * (d * (exit_px - entry) / entry - cost)
        trades.append((sym, idx[j], idx[b], pnl / RISK, d))
        free_from = b + 1
    return trades


def run_variant(args):
    tf, session, ema_n, stop_mode, cost, files = args
    tr = []
    for f in files:
        tr += simulate(f.name.split("_")[0], load(f, tf), tf, session, ema_n, stop_mode, cost)
    p = portfolio(tr)
    return (tf, session, ema_n, stop_mode, cost), stats(p[p.index < SPLIT]), stats(p[p.index >= SPLIT])


def main():
    files = sorted(DATA.glob("*_3m_730d.csv"))
    if "--smoke" in sys.argv:
        files = [f for f in files if f.name.startswith("BTCUSDT")]
    combos = [(tf, se, e, st, co, files) for tf in ("3m", "15m") for se in SESSIONS for e in (9, 11)
              for st in ("wick", "none") for co in (0.002, 0.0004)]
    print(f"EMA+VWAP: {len(combos)} settings x {len(files)} coins ...", flush=True)
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(run_variant, combos))
    rows = [dict(tf=k[0], session=k[1], ema=k[2], stop=k[3], cost=k[4],
                 **{f"y1_{a}": b for a, b in y1.items()}, **{f"y2_{a}": b for a, b in y2.items()})
            for k, y1, y2 in out]
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    for co, label in ((0.002, "0.20% costs (realistic)"), (0.0004, "0.04% costs (maker-only best case)")):
        t = df[df.cost == co].sort_values("y1_ret", ascending=False)
        print(f"\n=== {label}; sorted by Year 1; Return = % of equity ===")
        print(f"{'tf':<5}{'sess':<5}{'ema':>4}{'stop':>6} | {'Y1 trades':>9}{'win%':>6}{'ret%':>9}{'DD%':>8}"
              f" | {'Y2 trades':>9}{'win%':>6}{'ret%':>9}{'DD%':>8}")
        for _, r in t.iterrows():
            print(f"{r.tf:<5}{r.session:<5}{r.ema:>4}{r.stop:>6} | {r.y1_trades:>9}{r.y1_win:>6.1f}{r.y1_ret:>+9.1f}"
                  f"{r.y1_dd:>8.1f} | {r.y2_trades:>9}{r.y2_win:>6.1f}{r.y2_ret:>+9.1f}{r.y2_dd:>8.1f}")
        print(f"profitable in both years: {((t.y1_ret > 0) & (t.y2_ret > 0)).sum()} of {len(t)}")


if __name__ == "__main__":
    main()
