"""Run every strategy we have tested on gold (XAU/USD) only.

Data
  1h / 4h : Yahoo gold futures (GC=F), 1h candles Jul 2024 - Dec 2026 -> Year 1 / Year 2 test.
  15m/30m : Binance XAUUSDT perpetual, Dec 11 2025 - Dec 2026 (all that exists) -> Half 1 / Half 2.

Costs, round trip: 0.2% ("taker", Binance market orders + slippage) and 0.04% ("maker", limit orders).
Risk 1% per trade; results are summed R = % of the account. One position at a time.

    python backtest/gold_test.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backtest.futures_popular as fp          # noqa: E402
import backtest.blackout_test as bo            # noqa: E402
import backtest.ema_vwap_test as ev            # noqa: E402
import backtest.trend_resume_test as trm       # noqa: E402
from strategy.popular import STRATEGIES, atr, rsi, ema  # noqa: E402

COSTS = {"taker 0.2%": 0.002, "maker 0.04%": 0.0004}
Y_SPLIT = pd.Timestamp("2025-12-15")          # GC: Year 1 = Dec 2024 - Dec 2025, Year 2 after
Y_START = pd.Timestamp("2024-12-17")
H_SPLIT = pd.Timestamp("2026-06-15")          # XAUUSDT: Half 1 / Half 2
OUT = ROOT / "backtest" / "gold_results.csv"


def resample(df, rule):
    return df.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                  "close": "last", "volume": "sum"}).dropna()


def to_df(trades):
    """trades: iterable of (t_in, R, dir) -> DataFrame indexed by t_in."""
    t = pd.DataFrame(list(trades), columns=["t", "R", "dir"])
    if not t.empty:
        t["t"] = pd.to_datetime(t["t"])
        if getattr(t["t"].dt, "tz", None) is not None:
            t["t"] = t["t"].dt.tz_convert("UTC").dt.tz_localize(None)
    return t.set_index("t").sort_index()


def breakout(df, n=100, m=50, trail_atr=2.0, cost=0.002, trend=True):
    """Long-only: close above the prior n-bar high (and above EMA200), exit on close below the
    prior m-bar low or a trailing stop trail_atr x ATR below the highest close."""
    hh, ll = df.high.shift().rolling(n).max(), df.low.shift().rolling(m).min()
    e200, a = ema(df.close, 200), atr(df, 14)
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    hh, ll, e200, a = hh.to_numpy(), ll.to_numpy(), e200.to_numpy(), a.to_numpy()
    out, pos = [], False
    for i in range(250, len(df) - 1):
        if pos:
            if l[i] <= stop:
                px, done = min(o[i], stop), True
            elif c[i] < ll[i]:
                px, done = o[i + 1], True
            else:
                done = False
                stop = max(stop, c[i] - trail_atr * a[i])
            if done:
                out.append((df.index[ei], (px - entry) / dist - cost * entry / dist, 1))
                pos = False
                continue
        if not pos and c[i] > hh[i] and (not trend or c[i] > e200[i]) and a[i] > 0:
            entry, ei, dist = o[i + 1], i + 1, trail_atr * a[i]
            stop, pos = entry - dist, True
    return to_df(out)


def run_fp(df, signals, hours, cost, **ex):
    fp.COST = cost
    return to_df((t_in, R, d) for t_in, _, R, d in fp.simulate_coin(df, signals, hours_per_bar=hours, **ex))


def split_stats(tr, start, split, end=None):
    a = tr[(tr.index >= start) & (tr.index < split)]
    b = tr[tr.index >= split] if end is None else tr[(tr.index >= split) & (tr.index < end)]
    return fp.stats(a), fp.stats(b)


def main():
    gc1 = pd.read_csv(ROOT / "data/fx/GC_1h.csv", index_col="datetime", parse_dates=True)
    gc4 = resample(gc1, "4h")
    x15 = pd.read_csv(ROOT / "data/futures/XAUUSDT_15m_375d.csv", index_col="datetime", parse_dates=True)
    x15_utc = x15.copy(); x15_utc.index = x15_utc.index.tz_localize("UTC")
    x30_utc = resample(x15_utc, "30min")
    rows = []

    def add(group, name, cost_name, s1, s2, p1, p2):
        rows.append(dict(group=group, strategy=name, cost=cost_name, period1=p1, period2=p2,
                         t1=s1["trades"], win1=s1["win"], ret1=s1["ret"], dd1=s1["dd"],
                         t2=s2["trades"], win2=s2["win"], ret2=s2["ret"], dd2=s2["dd"]))

    for cname, cost in COSTS.items():
        # --- 1h and 4h on gold futures, Year 1 / Year 2 ---
        for tf, df, hours in (("1h", gc1, 1.0), ("4h", gc4, 4.0)):
            for sname, fn in STRATEGIES.items():
                sig = fn(df)
                for ename, ex in fp.EXITS.items():
                    tr = run_fp(df, sig, hours, cost, **ex)
                    add(f"{tf} popular", f"{sname} ({ename})", cname, *split_stats(tr, Y_START, Y_SPLIT), "Y1", "Y2")
            r, e200 = rsi(df.close, 14), ema(df.close, 200)
            no = pd.Series(False, index=df.index)
            for filt in (True, False):
                le = (r < 30) & ((df.close > e200) if filt else True)
                tr = run_fp(df, (le, no, no, no), hours, cost, stop_atr=3.0, rr=0.5,
                            use_signal_exit=False, max_hours=48)
                add(f"{tf} spot-style", f"Dip RSI<30{' + EMA200 filter' if filt else ''}", cname,
                    *split_stats(tr, Y_START, Y_SPLIT), "Y1", "Y2")
            for n, m in ((100, 50), (50, 25), (20, 10)):
                tr = breakout(df, n, m, cost=cost)
                add(f"{tf} spot-style", f"Breakout {n}/{m} + trail + EMA200", cname,
                    *split_stats(tr, Y_START, Y_SPLIT), "Y1", "Y2")

        # --- 15m popular strategies on Binance XAUUSDT, Half 1 / Half 2 ---
        h_start = x15.index[0] + pd.Timedelta(days=4)
        for sname, fn in STRATEGIES.items():
            sig = fn(x15)
            for ename, ex in fp.EXITS.items():
                tr = run_fp(x15, sig, 0.25, cost, **ex)
                add("15m popular", f"{sname} ({ename})", cname, *split_stats(tr, h_start, H_SPLIT), "H1", "H2")

        # --- Blackout (30m), all 24 settings ---
        bo.COST = cost
        for sess in bo.SESSIONS:
            for k in bo.K_GRID:
                for s in bo.S_GRID:
                    tr = to_df((t, R, d) for _, t, _, R, d in bo.simulate("XAU", x30_utc, sess, k, s))
                    add("Blackout 30m", f"Blackout {sess} K{k} S{s}", cname, *split_stats(tr, h_start, H_SPLIT), "H1", "H2")

        # --- EMA + VWAP cross (15m; no 3m gold history) ---
        df15 = ev.load(ROOT / "data/futures/XAUUSDT_15m_375d.csv", "15m")
        for sess in ev.SESSIONS:
            for n in (9, 11):
                for stop in ("wick", "none"):
                    tr = to_df((t, R, d) for _, t, _, R, d in ev.simulate("XAU", df15, "15m", sess, n, stop, cost))
                    add("EMA+VWAP 15m", f"EMA{n}+VWAP {sess} stop {stop}", cname, *split_stats(tr, h_start, H_SPLIT), "H1", "H2")

        # --- Trend resume (15m), base and the one-change variants ---
        xr = trm.load("data/futures/XAUUSDT_15m_375d.csv")
        for label, change in trm.VARIANTS:
            p = {**trm.BASE, **change}
            res = []
            for a, b in ((h_start, H_SPLIT), (H_SPLIT, pd.Timestamp("2026-12-18"))):
                trades, eq, mdd = trm.simulate(xr, p, 0.6, cost * 100, a, b, 22)
                s = trm.summarize(trades, eq, mdd)
                res.append(dict(trades=s["trades"], win=s["win"], ret=s["ret"], dd=s["dd"]))
            add("Trend resume 15m", f"Trend resume: {label}", cname, res[0], res[1], "H1", "H2")

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    print(f"Gold only. {len(df)} tests. Return = % of account at 1% risk per trade.\n"
          f"1h/4h: gold futures, Y1 = Dec 2024-Dec 2025, Y2 = Dec 2025-Dec 2026.\n"
          f"15m/30m: Binance XAUUSDT, H1 = Dec 2025-Jun 2026, H2 = Jun-Dec 2026.\n")
    for cname in COSTS:
        d = df[df.cost == cname].copy()
        both = d[(d.ret1 > 0) & (d.ret2 > 0) & (d.t1 >= 20) & (d.t2 >= 20)]
        print(f"=== costs {cname}: profitable in BOTH periods (>=20 trades each): {len(both)} of {len(d)}")
        for g, gd in d.groupby("group", sort=False):
            gb = both[both.group == g]
            print(f"  {g:18} {len(gb):>2}/{len(gd):<3} best by period 1: "
                  + ", ".join(f"{r.strategy} {r.ret1:+.0f}%/{r.ret2:+.0f}%" for r in gd.nlargest(2, 'ret1').itertuples()))
        if len(both):
            print("  passing tests:")
            for r in both.sort_values("ret2", ascending=False).itertuples():
                print(f"    {r.group:18} {r.strategy:44} {r.period1} {r.t1:>4}t {r.win1:>4.0f}% {r.ret1:>+7.1f}% dd {r.dd1:>5.1f} | "
                      f"{r.period2} {r.t2:>4}t {r.win2:>4.0f}% {r.ret2:>+7.1f}% dd {r.dd2:>5.1f}")
        print()


if __name__ == "__main__":
    main()
