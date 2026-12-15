"""Search for a strategy on <= 1h candles that wins more trades than it loses AND makes money.

Choose on Year 1 only, then check on Year 2 (unseen). Win rate alone is not enough:
a strategy can win 60% of trades and still lose money if the losses are bigger.

    python backtest/test_highwin.py
"""
import itertools
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.compare import load  # noqa: E402
from backtest.test_strategies import HEADER, line, run_one, summarize  # noqa: E402
from data.universe import pick_symbols  # noqa: E402

TIMEFRAMES = ["15m", "1h"]
MIN_TRADES_PER_COIN = 6

ENTRIES = {
    "RSI2<10":  ("MeanReversion", dict(rsi_period=2, rsi_entry=10, rsi_exit=60)),
    "RSI2<5":   ("MeanReversion", dict(rsi_period=2, rsi_entry=5, rsi_exit=60)),
    "RSI14<30": ("MeanReversion", dict(rsi_period=14, rsi_entry=30, rsi_exit=50)),
    "BB2.0":    ("BollingerDip", dict(devfactor=2.0)),
}
EXITS = {
    "signal exit":     dict(indicator_exit=True, stop_mult=2.5),
    "tgt1/stop2 48b":  dict(indicator_exit=False, target_mult=1.0, stop_mult=2.0, max_bars=48),
    "tgt1.5/stop3 48b": dict(indicator_exit=False, target_mult=1.5, stop_mult=3.0, max_bars=48),
}


def grid():
    v = {}
    for tf, (en, (strat, ep)), trend, btc, (ex, xp) in itertools.product(
            TIMEFRAMES, ENTRIES.items(), [0, 200], [False, True], EXITS.items()):
        name = f"{tf} {en}{' uptrend' if trend else ''}{' +BTC' if btc else ''} | {ex}"
        v[name] = (tf, strat, {**ep, **xp, "trend_period": trend, "regime": btc})
    return v


def run(variants, data, symbols, period):
    jobs = [(n, period, s, data[(s, tf)][period], data[("BTC/USDT", tf)][period], st, p)
            for n, (tf, st, p) in variants.items() for s in symbols]
    with ProcessPoolExecutor() as pool:
        res = [r for r in pool.map(run_one, jobs, chunksize=4) if r]
    out = {}
    for n in variants:
        rows = [r for r in res if r["variant"] == n]
        if rows:
            out[n] = summarize(rows)
    return out, res


def main():
    symbols = pick_symbols()
    data = {}
    for tf in TIMEFRAMES:
        for s in symbols:
            df = load(s, tf, False)
            mid = df.index[0] + (df.index[-1] - df.index[0]) / 2
            data[(s, tf)] = {"Year 1": df[df.index < mid], "Year 2": df[df.index >= mid]}
        print(f"{tf} data ready", flush=True)

    variants = grid()
    print(f"Year 1: testing {len(variants)} settings ...", flush=True)
    y1, r1 = run(variants, data, symbols, "Year 1")

    ok = {n: s for n, s in y1.items() if s["trades"] >= MIN_TRADES_PER_COIN}
    winners = {n: s for n, s in ok.items() if s["win"] > 50}
    passing = {n: s for n, s in winners.items() if s["median"] > 0 and s["avg"] > 0}
    print(f"\nYear 1: {len(winners)} of {len(ok)} settings win > 50% of trades; "
          f"{len(passing)} of those also make money")

    rank = lambda n: (y1[n]["median"], y1[n]["avg"])  # noqa: E731
    chosen = sorted(passing, key=rank, reverse=True)[:8]
    if len(chosen) < 8:   # fill up with the best high-win-rate settings, even if not profitable
        chosen += sorted(set(winners) - set(chosen), key=rank, reverse=True)[:8 - len(chosen)]

    print("\nChosen on Year 1:")
    print(HEADER)
    for n in chosen:
        print(line(n, y1[n]))

    y2, r2 = run({n: variants[n] for n in chosen}, data, symbols, "Year 2")
    print("\nSame settings on Year 2 - UNSEEN data:")
    print(HEADER)
    for n in chosen:
        print(line(n, y2[n]))

    final = [n for n in chosen if y2[n]["win"] > 50 and y2[n]["median"] > 0 and y2[n]["avg"] > 0]
    print(f"\nPASSED (win > 50% and profitable in BOTH years): {final or 'none'}")
    pd.DataFrame(r1 + r2).to_csv(Path(__file__).parent / "highwin_results.csv", index=False)


if __name__ == "__main__":
    main()
