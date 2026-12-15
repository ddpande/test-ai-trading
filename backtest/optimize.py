"""Honest parameter search: choose settings on Year 1, then check them on Year 2.

Year 2 is never used to choose anything. Only a result that holds up in Year 2 is evidence
of a real edge; a great Year 1 result on its own is probably overfitting.

    python backtest/optimize.py
"""
import itertools
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.compare import load, run_one  # noqa: E402
from data.universe import pick_symbols  # noqa: E402

TIMEFRAMES = ["1h", "4h"]
EMAS = [(10, 30), (20, 50), (20, 100), (50, 200)]
TREND = [0, 200]
EXITS = {                                   # name: strategy params
    "stop2/tgt3":  {"stop_mult": 2.0, "target_mult": 3.0},
    "stop2/tgt4":  {"stop_mult": 2.0, "target_mult": 4.0},
    "stop1.5/tgt3": {"stop_mult": 1.5, "target_mult": 3.0},
    "trail2":      {"trail_mult": 2.0},
    "trail3":      {"trail_mult": 3.0},
}
MIN_TRADES_PER_COIN = 6     # ignore settings that barely trade - too few trades prove nothing
TOP_K = 5


def summarize(rows):
    rets = [r["ret"] for r in rows]
    trades = sum(r["trades"] for r in rows)
    return {"avg": statistics.mean(rets), "median": statistics.median(rets),
            "profitable": sum(x > 0 for x in rets), "coins": len(rows),
            "trades": trades / len(rows),
            "win": sum(r["won"] for r in rows) / trades * 100 if trades else 0,
            "dd": statistics.mean(r["dd"] for r in rows)}


def run_period(variants, data, period):
    jobs = [(name, period, sym, data[(sym, tf)][period], params)
            for name, (tf, params) in variants.items()
            for sym in {s for s, t in data if t == tf}]
    with ProcessPoolExecutor() as pool:
        res = [r for r in pool.map(run_one, jobs, chunksize=8) if r]
    by = {}
    for r in res:
        by.setdefault(r["variant"], []).append(r)
    return {name: summarize(rows) for name, rows in by.items()}, res


def line(name, s):
    return (f"{name:<38}{s['avg']:>7.1f}%{s['median']:>8.1f}%{s['profitable']:>5}/{s['coins']:<3}"
            f"{s['trades']:>7.0f}{s['win']:>7.1f}%{s['dd']:>7.1f}%")


HEADER = f"{'Settings':<38}{'Avg':>8}{'Median':>9}{'Profit':>9}{'Trades':>7}{'Win %':>8}{'DD':>8}"


def main():
    symbols = pick_symbols()
    data = {}
    for tf in TIMEFRAMES:
        for sym in symbols:
            df = load(sym, tf, False)
            mid = df.index[0] + (df.index[-1] - df.index[0]) / 2
            data[(sym, tf)] = {"Year 1": df[df.index < mid], "Year 2": df[df.index >= mid]}

    variants = {}
    for tf, (fast, slow), trend, (exit_name, exit_params) in itertools.product(
            TIMEFRAMES, EMAS, TREND, EXITS.items()):
        name = f"{tf} EMA{fast}/{slow} {'trend200 ' if trend else ''}{exit_name}"
        variants[name] = (tf, {"fast": fast, "slow": slow, "trend_period": trend, **exit_params})
    print(f"Searching {len(variants)} settings on Year 1 ...")

    y1, y1_rows = run_period(variants, data, "Year 1")
    eligible = {n: s for n, s in y1.items() if s["trades"] >= MIN_TRADES_PER_COIN}
    ranked = sorted(eligible.items(), key=lambda kv: (kv[1]["median"], kv[1]["avg"]), reverse=True)

    print(f"\nTop {TOP_K} on Year 1 (of {len(eligible)} with >= {MIN_TRADES_PER_COIN} trades/coin)")
    print(HEADER)
    for name, s in ranked[:TOP_K]:
        print(line(name, s))
    print(f"Current bot on Year 1: ")
    print(line("1h EMA20/50 stop2/tgt3", y1["1h EMA20/50 stop2/tgt3"]))

    best = dict(ranked[:TOP_K])
    best["1h EMA20/50 stop2/tgt3"] = y1["1h EMA20/50 stop2/tgt3"]
    y2, y2_rows = run_period({n: variants[n] for n in best}, data, "Year 2")

    print("\nSame settings on Year 2 - UNSEEN data, this is the real test")
    print(HEADER)
    for name in best:
        print(line(name, y2[name]))

    pd.DataFrame(y1_rows + y2_rows).to_csv(Path(__file__).parent / "optimize_results.csv", index=False)


if __name__ == "__main__":
    main()
