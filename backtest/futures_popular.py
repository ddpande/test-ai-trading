"""Backtest popular strategies on Binance USDT-M futures, long AND short, 15m and 1h candles.

Two exit styles per strategy:
  "2:1 fixed"    stop 1.5 x ATR, take-profit 2 x the stop distance, close after 48h at the latest
  "signal exit"  stop 2 x ATR, no take-profit; close when the strategy's own exit signal fires
                 (e.g. the opposite crossover), after 7 days at the latest

Costs: 0.05% taker fee + 0.05% slippage on entry and exit (0.2% round trip). Funding ignored.
Risk: 1% of equity per trade, max 5 positions at once, one per coin. Stop is checked before
take-profit inside a candle (conservative); a gap through the stop fills at the open.

Honest test: pick on Year 1 (Dec 2024 - Dec 2025), judge on Year 2 (Dec 2025 - Dec 2026, unseen).

    python backtest/futures_popular.py
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.futures import FUT_DIR  # noqa: E402
from strategy.popular import STRATEGIES, atr  # noqa: E402

warnings.filterwarnings("ignore")

COST = 2 * (0.0005 + 0.0005)
MAX_OPEN = 5
SPLIT = pd.Timestamp("2025-12-15")
TIMEFRAMES = {"15m": 0.25, "1h": 1.0}          # hours per candle
EXITS = {
    "2:1 fixed":   dict(stop_atr=1.5, rr=2.0, use_signal_exit=False, max_hours=48),
    "signal exit": dict(stop_atr=2.0, rr=None, use_signal_exit=True, max_hours=168),
}


def simulate_coin(df, signals, stop_atr, rr, use_signal_exit, max_hours, hours_per_bar):
    """Walk through the candles one by one. Returns a list of trades (entry_time, exit_time, R, dir)."""
    le, se, lx, sx = (s.fillna(False).to_numpy() for s in signals)
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df, 14).to_numpy()
    idx = df.index
    max_bars = int(max_hours / hours_per_bar)
    trades, pos = [], 0
    for i in range(250, len(df) - 1):
        if pos != 0:
            # 1) stop / target during this candle
            done, exit_px = False, None
            if pos == 1:
                if l[i] <= stop:
                    exit_px, done = min(o[i], stop), True
                elif target is not None and h[i] >= target:
                    exit_px, done = max(o[i], target), True
            else:
                if h[i] >= stop:
                    exit_px, done = max(o[i], stop), True
                elif target is not None and l[i] <= target:
                    exit_px, done = min(o[i], target), True
            # 2) signal exit / time limit at this candle's close -> next open
            if not done:
                sig_exit = use_signal_exit and ((pos == 1 and lx[i]) or (pos == -1 and sx[i]))
                if sig_exit or i - entry_i >= max_bars:
                    exit_px, done = o[i + 1], True
                    i_exit = i + 1
                else:
                    i_exit = None
            else:
                i_exit = i
            if done:
                R = pos * (exit_px - entry) / dist - COST * entry / dist
                trades.append((idx[entry_i], idx[i_exit], R, pos))
                pos = 0
        # 3) new entry on this candle's close -> next open
        if pos == 0 and np.isfinite(a[i]) and a[i] > 0:
            d = 1 if le[i] else -1 if se[i] else 0
            if d:
                entry, entry_i = o[i + 1], i + 1
                dist = stop_atr * a[i]
                stop = entry - d * dist
                target = entry + d * rr * dist if rr else None
                pos = d
    return trades


def portfolio(trades):
    """Apply 'max 5 open at once' across all coins, in time order."""
    trades = sorted(trades, key=lambda t: t[1])
    open_until, taken = [], []
    for sym, t_in, t_out, R, d in trades:
        open_until = [x for x in open_until if x > t_in]
        if len(open_until) >= MAX_OPEN:
            continue
        open_until.append(t_out)
        taken.append((t_in, R, d))
    return pd.DataFrame(taken, columns=["t", "R", "dir"]).set_index("t").sort_index()


def stats(tr):
    if tr.empty:
        return dict(trades=0, win=0.0, avgR=0.0, ret=0.0, dd=0.0, long_ret=0.0, short_ret=0.0)
    eq = tr.R.cumsum()
    return dict(trades=len(tr), win=(tr.R > 0).mean() * 100, avgR=tr.R.mean(), ret=tr.R.sum(),
                dd=(eq.cummax().clip(lower=0) - eq).max(),
                long_ret=tr.R[tr.dir == 1].sum(), short_ret=tr.R[tr.dir == -1].sum())


def run_combo(args):
    tf, strat_name, exit_name = args
    hours = TIMEFRAMES[tf]
    all_trades = []
    for f in sorted(FUT_DIR.glob(f"*_{tf}_730d.csv")):
        df = pd.read_csv(f, index_col="datetime", parse_dates=True)
        if len(df) < 2000:
            continue
        sig = STRATEGIES[strat_name](df)
        for t in simulate_coin(df, sig, hours_per_bar=hours, **EXITS[exit_name]):
            all_trades.append((f.name.split("_")[0],) + t)
    tr = portfolio(all_trades)
    return (tf, strat_name, exit_name), stats(tr[tr.index < SPLIT]), stats(tr[tr.index >= SPLIT])


def line(name, s):
    return (f"{name:<44}{s['trades']:>7}{s['win']:>7.1f}%{s['avgR']:>+8.3f}{s['ret']:>+9.1f}%"
            f"{s['dd']:>8.1f}%{s['long_ret']:>+9.1f}%{s['short_ret']:>+9.1f}%")


HEAD = (f"{'Strategy':<44}{'Trades':>7}{'Win %':>8}{'Avg R':>8}{'Return':>10}{'Max DD':>9}"
        f"{'Longs':>10}{'Shorts':>9}")


def main():
    combos = [(tf, s, e) for tf in TIMEFRAMES for s in STRATEGIES for e in EXITS]
    print(f"Testing {len(combos)} combinations (11 strategies x 2 exits x 2 timeframes) ...", flush=True)
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(run_combo, combos))
    y1 = {k: a for k, a, _ in res}
    y2 = {k: b for k, _, b in res}
    name = lambda k: f"{k[0]:<4}{k[1]} | {k[2]}"  # noqa: E731

    print("\n=== YEAR 1 (Dec 2024 - Dec 2025), all combinations, best first ===")
    print(HEAD)
    order = sorted(y1, key=lambda k: y1[k]["ret"], reverse=True)
    for k in order:
        print(line(name(k), y1[k]))

    picks = [k for k in order if y1[k]["ret"] > 0 and y1[k]["trades"] >= 50][:8]
    print("\n=== YEAR 2 (Dec 2025 - Dec 2026, UNSEEN) for every combination that made money in Year 1 ===")
    print(HEAD)
    for k in picks:
        print(line(name(k), y2[k]))
    if not picks:
        print("(none made money in Year 1)")

    both = [k for k in y1 if y1[k]["ret"] > 0 and y2[k]["ret"] > 0 and y1[k]["trades"] >= 50]
    print(f"\nProfitable in BOTH years: {len(both)} of {len(combos)}")
    for k in sorted(both, key=lambda k: y1[k]["ret"] + y2[k]["ret"], reverse=True):
        print(f"  {name(k):<44} Y1 {y1[k]['ret']:+6.1f}% (DD {y1[k]['dd']:.0f}%)   "
              f"Y2 {y2[k]['ret']:+6.1f}% (DD {y2[k]['dd']:.0f}%)   win {y1[k]['win']:.0f}% / {y2[k]['win']:.0f}%")

    rows = [{"timeframe": k[0], "strategy": k[1], "exit": k[2],
             **{f"y1_{a}": b for a, b in y1[k].items()}, **{f"y2_{a}": b for a, b in y2[k].items()}}
            for k in y1]
    pd.DataFrame(rows).to_csv(Path(__file__).parent / "futures_popular_results.csv", index=False)


if __name__ == "__main__":
    main()
