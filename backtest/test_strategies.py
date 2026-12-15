"""Test new strategy types honestly: choose settings on Year 1, judge them on Year 2.

    python backtest/test_strategies.py
"""
import itertools
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import backtrader as bt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from backtest.compare import load  # noqa: E402
from data.universe import pick_symbols  # noqa: E402
from strategy.alternatives import STRATEGIES  # noqa: E402

TIMEFRAMES = ["1h", "4h"]
MIN_TRADES_PER_COIN = 6
PERIODS = ("Year 1", "Year 2")


def variant_grid():
    base = []
    for (rp, re, rx), trend in itertools.product([(2, 10, 60), (2, 5, 60), (14, 30, 50)], [0, 200]):
        base.append(("MeanReversion", f"dip RSI{rp}<{re}{' uptrend' if trend else ''}",
                     dict(rsi_period=rp, rsi_entry=re, rsi_exit=rx, trend_period=trend)))
    for (n, m), trail in itertools.product([(20, 10), (55, 20), (100, 50)], [False, True]):
        base.append(("Breakout", f"breakout {n}/{m}{' trail' if trail else ''}",
                     dict(entry_period=n, exit_period=m, trail=trail)))
    for dev, trend in itertools.product([2.0, 2.5], [0, 200]):
        base.append(("BollingerDip", f"bollinger {dev}sd{' uptrend' if trend else ''}",
                     dict(devfactor=dev, trend_period=trend)))
    base.append(("EmaCross", "ema20/50 stop2/tgt3 (current)", dict(stop_mult=2.0, target_mult=3.0)))
    base.append(("EmaCross", "ema20/50 trail2", dict(stop_mult=2.0, trail=True)))

    variants = {}
    for tf, regime, (strat, label, params) in itertools.product(TIMEFRAMES, [False, True], base):
        name = f"{tf} {label}{' +BTC filter' if regime else ''}"
        variants[name] = (tf, strat, {**params, "regime": regime})
    return variants


def run_one(job):
    name, period, symbol, df, btc, strat, params = job
    if len(df) < 300:
        return None
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    if params.get("regime"):
        cerebro.adddata(bt.feeds.PandasData(dataname=btc))
    cerebro.addstrategy(STRATEGIES[strat], **params)
    cerebro.broker.setcash(config.STARTING_CASH)
    cerebro.broker.setcommission(commission=config.FEE_RATE)
    cerebro.broker.set_slippage_perc(0.0005)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="t")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
    s = cerebro.run()[0]
    t = s.analyzers.t.get_analysis()
    return {"variant": name, "period": period, "symbol": symbol,
            "ret": (cerebro.broker.getvalue() / config.STARTING_CASH - 1) * 100,
            "trades": t.get("total", {}).get("closed", 0),
            "won": t.get("won", {}).get("total", 0),
            "dd": s.analyzers.dd.get_analysis()["max"]["drawdown"]}


def summarize(rows):
    rets = [r["ret"] for r in rows]
    trades = sum(r["trades"] for r in rows)
    return {"avg": statistics.mean(rets), "median": statistics.median(rets),
            "profitable": sum(x > 0 for x in rets), "coins": len(rows),
            "trades": trades / len(rows),
            "win": sum(r["won"] for r in rows) / trades * 100 if trades else 0,
            "dd": statistics.mean(r["dd"] for r in rows)}


def line(name, s):
    return (f"{name:<46}{s['avg']:>7.1f}%{s['median']:>8.1f}%{s['profitable']:>5}/{s['coins']:<3}"
            f"{s['trades']:>7.0f}{s['win']:>7.1f}%{s['dd']:>7.1f}%")


HEADER = f"{'Strategy':<46}{'Avg':>8}{'Median':>9}{'Profit':>9}{'Trades':>7}{'Win %':>8}{'DD':>8}"


def main():
    symbols = pick_symbols()
    data = {}
    for tf in TIMEFRAMES:
        for sym in symbols:
            df = load(sym, tf, False)
            mid = df.index[0] + (df.index[-1] - df.index[0]) / 2
            data[(sym, tf)] = {"Year 1": df[df.index < mid], "Year 2": df[df.index >= mid]}

    variants = variant_grid()
    print(f"Testing {len(variants)} strategy settings on {len(symbols)} coins, 2 years ...", flush=True)
    jobs = [(name, period, sym, data[(sym, tf)][period], data[("BTC/USDT", tf)][period], strat, params)
            for name, (tf, strat, params) in variants.items()
            for sym in symbols for period in PERIODS]
    with ProcessPoolExecutor() as pool:
        results = [r for r in pool.map(run_one, jobs, chunksize=8) if r]
    pd.DataFrame(results).to_csv(Path(__file__).parent / "strategy_results.csv", index=False)

    s = {p: {} for p in PERIODS}
    for p in PERIODS:
        for name in variants:
            rows = [r for r in results if r["variant"] == name and r["period"] == p]
            if rows:
                s[p][name] = summarize(rows)

    # choose on Year 1 only
    eligible = {n: v for n, v in s["Year 1"].items() if v["trades"] >= MIN_TRADES_PER_COIN}
    rank = lambda n: (eligible[n]["median"], eligible[n]["avg"])  # noqa: E731
    chosen = sorted(eligible, key=rank, reverse=True)[:6]
    for family in STRATEGIES:                       # also the best of each type
        fam = [n for n in eligible if variants[n][1] == family]
        if fam:
            best = max(fam, key=rank)
            if best not in chosen:
                chosen.append(best)

    print("\nChosen using Year 1 only (top 6 overall + best of each type):")
    print(HEADER)
    for n in chosen:
        print(line(n, s["Year 1"][n]))
    print("\nThe same settings on Year 2 - UNSEEN data:")
    print(HEADER)
    for n in chosen:
        print(line(n, s["Year 2"][n]))

    both = [n for n in eligible if s["Year 1"][n]["median"] > 0 and s["Year 2"][n]["median"] > 0]
    print(f"\nSettings with a positive median in BOTH years: {len(both)} of {len(eligible)}")
    for n in both:
        print(f"  {n:<46} Y1 {s['Year 1'][n]['avg']:+.1f}%  Y2 {s['Year 2'][n]['avg']:+.1f}%")


if __name__ == "__main__":
    main()
