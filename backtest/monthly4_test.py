"""Month-by-month backtest of the 4 recommended crypto-futures strategies.

  1. Supertrend 1h       flip = entry, opposite flip = exit, stop 2 x ATR, max 7 days.
                         Settings 10/3, 14/3.5, 20/4 (picked from earlier results, so NOT unseen data).
  2. Donchian 4h         close beyond the prior N-bar high/low, in the direction of EMA200;
                         exit on a close beyond the prior M-bar opposite extreme or a 2 x ATR trailing
                         stop. 20/10 and 50/25. 4h candles are built from the 1h files.
  3. Supertrend + funding filter (rules fixed before running, not tuned):
       absolute  no long if funding >= 0.03% / 8h (3x the 0.01% base), no short if <= -0.01%
       relative  no long if funding > 0.01% and in the top 10% of its last 30 days,
                 no short if funding < 0 and in the bottom 10% of its last 30 days
  4. Liquidation-cascade fade, 15m. No liquidation history exists in the data, so a stand-in:
     a candle with range > 3 x ATR and volume > 3 x its 20-bar median. Fade it if, within the next
     3 candles, price closes back past the spike candle's close. Stop 0.25 x ATR beyond the spike
     extreme, target the spike candle's open (about 50-100% of the move), max 24h.

Every strategy: long and short, all coins in data/futures (gold excluded), 1% risk per trade,
max 5 open at once per strategy, one per coin. Costs 0.2% round trip (taker + slippage), plus
funding paid/received while a trade is open (spread over the hours held). Results in R summed
= % of the account at 1% risk. Combined = all four at 0.5% risk each (best Supertrend variant
choice is made on Year 1 only).

    python backtest/monthly4_test.py
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.futures import FUT_DIR  # noqa: E402
from strategy.popular import atr, ema, supertrend  # noqa: E402

warnings.filterwarnings("ignore")
COST = 0.002
MAX_OPEN = 5
START, SPLIT = pd.Timestamp("2024-12-15"), pd.Timestamp("2025-12-15")
EXCLUDE = {"XAUUSDT"}


def resample(df, rule):
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "funding" in df:
        agg["funding"] = "last"
    return df.resample(rule).agg(agg).dropna(subset=["close"])


def load(name, tf):
    df = pd.read_csv(FUT_DIR / f"{name}_{tf}_730d.csv", index_col="datetime", parse_dates=True)
    ext = FUT_DIR / f"{name}_1h_730d_extras.csv"
    fu = pd.read_csv(ext, index_col="datetime", parse_dates=True).funding if ext.exists() else None
    if fu is None:
        df["funding"] = 0.0
    else:
        df["funding"] = fu.reindex(df.index, method="ffill").shift(1).fillna(0.0)  # known rate only
    return df


def simulate(df, le, se, lx, sx, stop_dist, hours_per_bar, max_hours, trail_atr=None,
             tgt_l=None, tgt_s=None, stop_l=None, stop_s=None):
    """Bar-by-bar. Entry on next open after a signal. Stop checked before target in a candle.
    stop_dist: array of stop distances (price) set at the signal bar.
    stop_l / stop_s / tgt_l / tgt_s: optional per-signal-bar absolute stop / target prices.
    Returns [(entry_time, exit_time, R, dir)]."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df, 14).to_numpy()
    fund = df["funding"].to_numpy() * hours_per_bar / 8.0       # funding per bar, as a fraction
    le, se, lx, sx = (np.asarray(x, bool) for x in (le, se, lx, sx))
    idx, max_bars = df.index, int(max_hours / hours_per_bar)
    out, pos = [], 0
    for i in range(250, len(df) - 1):
        if pos:
            px = None
            if pos == 1 and l[i] <= stop:
                px, ix = min(o[i], stop), i
            elif pos == -1 and h[i] >= stop:
                px, ix = max(o[i], stop), i
            elif target is not None and pos == 1 and h[i] >= target:
                px, ix = max(o[i], target), i
            elif target is not None and pos == -1 and l[i] <= target:
                px, ix = min(o[i], target), i
            elif (pos == 1 and lx[i]) or (pos == -1 and sx[i]) or i - ei >= max_bars:
                px, ix = o[i + 1], i + 1
            if px is not None:
                paid = fund[ei:ix].sum() * pos                     # longs pay positive funding
                R = (pos * (px - entry) - COST * entry - paid * entry) / dist
                out.append((idx[ei], idx[ix], R, pos))
                pos = 0
            elif trail_atr:
                stop = max(stop, c[i] - trail_atr * a[i]) if pos == 1 else min(stop, c[i] + trail_atr * a[i])
        if not pos:
            d = 1 if le[i] else -1 if se[i] else 0
            if d and np.isfinite(stop_dist[i]) and stop_dist[i] > 0:
                entry, ei = o[i + 1], i + 1
                fixed = (stop_l if d == 1 else stop_s)
                stop = fixed[i] if fixed is not None else entry - d * stop_dist[i]
                dist = abs(entry - stop)
                if dist <= 0 or (d == 1 and stop >= entry) or (d == -1 and stop <= entry):
                    continue
                tg = tgt_l if d == 1 else tgt_s
                target = tg[i] if tg is not None else None
                if target is not None and (not np.isfinite(target) or d * (target - entry) <= 0):
                    continue
                pos = d
    return out


# ---------------------------------------------------------------- strategies (one coin)
def funding_filter(df, kind):
    f = df["funding"]
    if kind == "absolute":
        return (f < 0.0003).to_numpy(), (f > -0.0001).to_numpy()
    hi = f.rolling(24 * 30, min_periods=24 * 7).quantile(0.9)
    lo = f.rolling(24 * 30, min_periods=24 * 7).quantile(0.1)
    return (~((f > 0.0001) & (f >= hi))).to_numpy(), (~((f < 0) & (f <= lo))).to_numpy()


def run_supertrend(df, n, m, filt=None):
    le, se, lx, sx = (s.fillna(False).to_numpy() for s in supertrend(df, n, m))
    if filt:
        ok_l, ok_s = funding_filter(df, filt)
        le, se = le & ok_l, se & ok_s
    return simulate(df, le, se, lx, sx, 2.0 * atr(df, 14).to_numpy(), 1.0, 168)


def run_donchian(df1h, n, m):
    df = resample(df1h, "4h")
    hh, ll = df.high.shift().rolling(n).max(), df.low.shift().rolling(n).min()
    xl, xh = df.low.shift().rolling(m).min(), df.high.shift().rolling(m).max()
    e = ema(df.close, 200)
    le = ((df.close > hh) & (df.close > e)).to_numpy()
    se = ((df.close < ll) & (df.close < e)).to_numpy()
    lx, sx = (df.close < xl).to_numpy(), (df.close > xh).to_numpy()
    return simulate(df, le, se, lx, sx, 2.0 * atr(df, 14).to_numpy(), 4.0, 24 * 30, trail_atr=2.0)


def run_cascade(df):
    a = atr(df, 14)
    rng = df.high - df.low
    spike = (rng > 3 * a.shift()) & (df.volume > 3 * df.volume.shift().rolling(20).median())
    down, up = spike & (df.close < df.open), spike & (df.close > df.open)
    o, c, l, h = df.open, df.close, df.low, df.high
    n = len(df)
    le, se = np.zeros(n, bool), np.zeros(n, bool)
    stop_l, stop_s = np.full(n, np.nan), np.full(n, np.nan)
    tgt_l, tgt_s = np.full(n, np.nan), np.full(n, np.nan)
    dn_i, up_i = np.flatnonzero(down.to_numpy()), np.flatnonzero(up.to_numpy())
    cv, ov, lv, hv, av = c.to_numpy(), o.to_numpy(), l.to_numpy(), h.to_numpy(), a.to_numpy()
    for i in dn_i:
        for j in range(i + 1, min(i + 4, n)):
            if lv[j] < lv[i]:
                break                                       # cascade still going: no trade
            if cv[j] > cv[i] and cv[j] > ov[j]:
                le[j], stop_l[j], tgt_l[j] = True, lv[i] - 0.25 * av[i], ov[i]
                break
    for i in up_i:
        for j in range(i + 1, min(i + 4, n)):
            if hv[j] > hv[i]:
                break
            if cv[j] < cv[i] and cv[j] < ov[j]:
                se[j], stop_s[j], tgt_s[j] = True, hv[i] + 0.25 * av[i], ov[i]
                break
    never = np.zeros(n, bool)
    return simulate(df, le, se, never, never, np.ones(n), 0.25, 24,
                    tgt_l=tgt_l, tgt_s=tgt_s, stop_l=stop_l, stop_s=stop_s)


VARIANTS = {
    "1 Supertrend 10/3":            ("1h", lambda d: run_supertrend(d, 10, 3.0)),
    "1 Supertrend 14/3.5":          ("1h", lambda d: run_supertrend(d, 14, 3.5)),
    "1 Supertrend 20/4":            ("1h", lambda d: run_supertrend(d, 20, 4.0)),
    "2 Donchian 4h 20/10":          ("1h", lambda d: run_donchian(d, 20, 10)),
    "2 Donchian 4h 50/25":          ("1h", lambda d: run_donchian(d, 50, 25)),
    "3 ST 10/3 + funding abs":      ("1h", lambda d: run_supertrend(d, 10, 3.0, "absolute")),
    "3 ST 10/3 + funding rel":      ("1h", lambda d: run_supertrend(d, 10, 3.0, "relative")),
    "3 ST 14/3.5 + funding abs":    ("1h", lambda d: run_supertrend(d, 14, 3.5, "absolute")),
    "3 ST 14/3.5 + funding rel":    ("1h", lambda d: run_supertrend(d, 14, 3.5, "relative")),
    "3 ST 20/4 + funding abs":      ("1h", lambda d: run_supertrend(d, 20, 4.0, "absolute")),
    "3 ST 20/4 + funding rel":      ("1h", lambda d: run_supertrend(d, 20, 4.0, "relative")),
    "4 Cascade fade 15m":           ("15m", run_cascade),
}


def coins(tf):
    for f in sorted(FUT_DIR.glob(f"*_{tf}_730d.csv")):
        name = f.name.split("_")[0]
        if name not in EXCLUDE:
            yield name


def run_one(job):
    variant, name = job
    tf, fn = VARIANTS[variant]
    df = load(name, tf)
    if len(df) < (2000 if tf == "1h" else 8000):
        return variant, []
    return variant, [(name,) + t for t in fn(df)]


def portfolio(trades):
    """Max 5 open at once, one per coin, in time order. Indexed by exit time (when P&L is booked)."""
    trades = sorted(trades, key=lambda t: t[1])
    open_pos, taken = [], []
    for sym, t_in, t_out, R, d in trades:
        open_pos = [(s, x) for s, x in open_pos if x > t_in]
        if len(open_pos) >= MAX_OPEN or any(s == sym for s, _ in open_pos):
            continue
        open_pos.append((sym, t_out))
        taken.append((t_out, R, d))
    tr = pd.DataFrame(taken, columns=["t", "R", "dir"]).set_index("t").sort_index()
    return tr[tr.index >= START]


def monthly(tr):
    return tr.R.resample("MS").sum()


def summary(tr, m):
    eq = tr.R.cumsum()
    dd = (eq.cummax().clip(lower=0) - eq).max() if len(eq) else 0.0
    y1, y2 = tr.R[tr.index < SPLIT].sum(), tr.R[tr.index >= SPLIT].sum()
    return dict(trades=len(tr), win=(tr.R > 0).mean() * 100 if len(tr) else 0, y1=y1, y2=y2,
                dd=dd, months=len(m), pos_months=int((m > 0).sum()), avg_month=m.mean(),
                median_month=m.median(), worst=m.min(), best=m.max(),
                worst_streak=worst_streak(m))


def worst_streak(m):
    best = cur = 0
    for v in m:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return best


def main():
    jobs = [(v, n) for v, (tf, _) in VARIANTS.items() for n in coins(tf)]
    print(f"Running {len(VARIANTS)} variants over {len(jobs)} coin runs ...", flush=True)
    trades = {v: [] for v in VARIANTS}
    with ProcessPoolExecutor() as pool:
        for v, t in pool.map(run_one, jobs, chunksize=2):
            trades[v] += t
    port = {v: portfolio(t) for v, t in trades.items()}
    mon = {v: monthly(port[v]) for v in VARIANTS}
    months = pd.date_range(START.to_period("M").to_timestamp(), max(m.index.max() for m in mon.values()), freq="MS")
    mon = {v: m.reindex(months, fill_value=0.0) for v, m in mon.items()}

    # Combined: per group, pick the variant with the best Year-1 return only, then 0.5% risk each.
    picks = {}
    for g in "1234":
        cands = [v for v in VARIANTS if v.startswith(g)]
        picks[g] = max(cands, key=lambda v: port[v].R[port[v].index < SPLIT].sum())
    comb_tr = pd.concat([port[v] for v in picks.values()]).sort_index()
    comb_tr["R"] *= 0.5
    port["Combined (Y1 picks, 0.5% each)"] = comb_tr
    mon["Combined (Y1 picks, 0.5% each)"] = monthly(comb_tr).reindex(months, fill_value=0.0)

    head = (f"{'Strategy':<32}{'Trades':>7}{'Win%':>6}{'Y1 ret':>8}{'Y2 ret':>8}{'MaxDD':>7}"
            f"{'+months':>9}{'Avg/mo':>8}{'Med/mo':>8}{'Worst':>7}{'Best':>7}{'LoseRun':>8}")
    print("\n=== Summary (R summed = % of account at 1% risk; Y1 Dec24-Dec25, Y2 Dec25-Dec26) ===")
    print(head)
    rows = []
    for v in port:
        s = summary(port[v], mon[v])
        rows.append({"strategy": v, **s})
        print(f"{v:<32}{s['trades']:>7}{s['win']:>6.1f}{s['y1']:>+8.1f}{s['y2']:>+8.1f}{s['dd']:>7.1f}"
              f"{s['pos_months']:>5}/{s['months']:<3}{s['avg_month']:>+8.1f}{s['median_month']:>+8.1f}"
              f"{s['worst']:>+7.1f}{s['best']:>+7.1f}{s['worst_streak']:>8}")
    print("\nCombined uses (chosen on Year 1 only):", ", ".join(picks.values()))

    table = pd.DataFrame(mon).round(1)
    table.index = table.index.strftime("%Y-%m")
    print("\n=== Month by month (% of account) ===")
    short = {v: v.split(" ", 1)[0] + " " + v.split(" ", 1)[1][:14] for v in table.columns}
    print(table.rename(columns=short).to_string())

    out = Path(__file__).parent
    pd.DataFrame(rows).to_csv(out / "monthly4_results.csv", index=False)
    table.to_csv(out / "monthly4_by_month.csv")


if __name__ == "__main__":
    main()
