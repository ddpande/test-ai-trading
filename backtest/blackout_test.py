"""
Crypto version of the "Blackout" strategy from a VADER promo video (originally Nasdaq futures, 30m).

Rules as described in the video, with the hidden numbers filled in by a grid:
  1. Barrier around the session open, sized off the PREVIOUS session's range:
         upper = open + K * prev_range,  lower = open - K * prev_range
  2. Enter on the first 30m candle that CLOSES outside the barrier and on the same side of the
     session VWAP (long: close > upper and close > VWAP; short: close < lower and close < VWAP).
     Fill at the next candle's open. One trade per coin per session.
  3. Fixed stop = S * prev_range, fixed target = 2 x stop (2:1). Out before the session ends.

Two "sessions", since crypto never closes:
  utc - the UTC calendar day. Entries until 20:00 UTC, everything closed at 23:30 UTC.
  us  - New York stock hours 09:30-16:00 (handles daylight saving). Entries until 14:30 NY,
        everything closed at 15:30 NY ("well before the close").

Same honest test as the other research: 50 futures coins, 0.2% round-trip costs, 1% risk per trade,
max 5 positions at once, Year 1 (Dec 2024 - Dec 2025) to choose, Year 2 (Dec 2025 - Dec 2026) unseen.
Trades whose stop is closer than 0.5% of the price are skipped (fees would be most of the risk).
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.futures_popular import COST, SPLIT, portfolio, stats  # noqa: E402

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "data" / "futures"
OUT = Path(__file__).resolve().parent / "blackout_results.csv"
RR = 2.0
MIN_STOP_PCT = 0.005
SESSIONS = {
    #       tz,                 start,   end,     last entry, flat at
    "utc": ("UTC",              "00:00", "24:00", "20:00",    "23:30"),
    "us":  ("America/New_York", "09:30", "16:00", "14:30",    "15:30"),
}
K_GRID = [0.25, 0.5, 0.75, 1.0]
S_GRID = [0.25, 0.5, 0.75]


def load_30m(path):
    df = pd.read_csv(path, index_col="datetime", parse_dates=True)
    df.index = df.index.tz_localize("UTC")
    return df.resample("30min").agg({"open": "first", "high": "max", "low": "min",
                                     "close": "last", "volume": "sum"}).dropna()


def _minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def sessions_of(df, session):
    """Yield (date, frame) for each session, in local time, with 30m bars inside the session."""
    tz, start, end, _, _ = SESSIONS[session]
    loc = df.tz_convert(tz)
    mins = loc.index.hour * 60 + loc.index.minute
    inside = (mins >= _minutes(start)) & (mins < _minutes(end))
    loc = loc[inside]
    return [(d, g) for d, g in loc.groupby(loc.index.date) if len(g) >= 4]


def simulate(sym, df, session, k, s):
    _, _, _, last_entry, flat_at = SESSIONS[session]
    le, fa = _minutes(last_entry), _minutes(flat_at)
    trades, prev_range = [], None
    for _, g in sessions_of(df, session):
        o, h, l, c, v = (g[x].to_numpy() for x in ("open", "high", "low", "close", "volume"))
        mins = g.index.hour * 60 + g.index.minute
        rng_today = h.max() - l.min()
        if prev_range is None or prev_range <= 0:
            prev_range = rng_today
            continue
        R0 = prev_range
        prev_range = rng_today
        upper, lower = o[0] + k * R0, o[0] - k * R0
        tp = (h + l + c) / 3
        vwap = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1e-12)
        # signal on the close of bar i, entry at bar i+1 open; bar i must close by the last-entry time
        can = (mins + 30 <= le)
        long_sig = can & (c > upper) & (c > vwap)
        short_sig = can & (c < lower) & (c < vwap)
        sig = np.flatnonzero(long_sig | short_sig)
        if not len(sig) or sig[0] + 1 >= len(g):
            continue
        i = sig[0]
        d = 1 if long_sig[i] else -1
        j = i + 1
        entry = o[j]
        stop_dist = s * R0
        if stop_dist < MIN_STOP_PCT * entry:
            continue
        stop, target = entry - d * stop_dist, entry + d * RR * stop_dist
        exit_px, t_out = None, None
        last = np.flatnonzero(mins + 30 <= fa)
        last = last[-1] if len(last) else len(g) - 1
        for b in range(j, last + 1):
            if d == 1:
                if o[b] <= stop:   exit_px = o[b]
                elif l[b] <= stop: exit_px = stop
                elif o[b] >= target: exit_px = o[b]
                elif h[b] >= target: exit_px = target
            else:
                if o[b] >= stop:   exit_px = o[b]
                elif h[b] >= stop: exit_px = stop
                elif o[b] <= target: exit_px = o[b]
                elif l[b] <= target: exit_px = target
            if exit_px is not None:
                t_out = g.index[b]
                break
        if exit_px is None:
            exit_px, t_out = c[last], g.index[last]
        R = d * (exit_px - entry) / stop_dist - COST * entry / stop_dist
        trades.append((sym, g.index[j].tz_convert("UTC").tz_localize(None),
                       t_out.tz_convert("UTC").tz_localize(None), R, d))
    return trades


def run_variant(args):
    session, k, s, files = args
    tr = []
    for f in files:
        sym = f.name.split("_")[0]
        tr += simulate(sym, load_30m(f), session, k, s)
    res = {}
    for scope, sub in (("all", tr), ("BTC", [t for t in tr if t[0] == "BTCUSDT"])):
        p = portfolio(sub)
        res[scope] = (stats(p[p.index < SPLIT]), stats(p[p.index >= SPLIT]))
    return (session, k, s), res


def main():
    files = sorted(DATA.glob("*_15m_730d.csv"))
    if "--smoke" in sys.argv:
        files = [f for f in files if f.name.startswith("BTCUSDT")]
    combos = [(se, k, s, files) for se in SESSIONS for k in K_GRID for s in S_GRID]
    print(f"Blackout: {len(combos)} settings x {len(files)} coins (30m, 2:1, 0.2% costs) ...", flush=True)
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(run_variant, combos))
    rows = []
    for (se, k, s), res in out:
        for scope, (y1, y2) in res.items():
            rows.append(dict(session=se, K=k, S=s, coins=scope,
                             **{f"y1_{a}": b for a, b in y1.items()},
                             **{f"y2_{a}": b for a, b in y2.items()}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    for scope in ("all", "BTC"):
        t = df[df.coins == scope].sort_values("y1_ret", ascending=False)
        print(f"\n=== {scope} coins (sorted by Year 1; Return = sum of R at 1% risk) ===")
        print(f"{'session':<8}{'K':>5}{'S':>6} | {'Y1 trades':>9}{'win%':>7}{'ret%':>8}{'DD%':>7}"
              f" | {'Y2 trades':>9}{'win%':>7}{'ret%':>8}{'DD%':>7}")
        for _, r in t.iterrows():
            print(f"{r.session:<8}{r.K:>5}{r.S:>6} | {r.y1_trades:>9}{r.y1_win:>7.1f}{r.y1_ret:>+8.1f}{r.y1_dd:>7.1f}"
                  f" | {r.y2_trades:>9}{r.y2_win:>7.1f}{r.y2_ret:>+8.1f}{r.y2_dd:>7.1f}")
        both = t[(t.y1_ret > 0) & (t.y2_ret > 0)]
        print(f"profitable in both years: {len(both)} of {len(t)}")


if __name__ == "__main__":
    main()
