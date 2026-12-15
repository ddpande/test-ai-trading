"""Compare strategy variants on all coins, over two separate years.

A variant is only trustworthy if it does well in BOTH years. Doing well in one year and
badly in the other usually means luck, or a strategy tuned to that year's market.

    python backtest/compare.py            # uses cached data, downloads what's missing
    python backtest/compare.py --refresh  # re-download
"""
import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import backtrader as bt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from data.fetch import DATA_DIR, fetch_ohlcv  # noqa: E402
from data.universe import pick_symbols  # noqa: E402
from strategy.ema_rsi import EmaRsiStrategy  # noqa: E402

DAYS = 730
VARIANTS = {
    "A  1h  current":                ("1h", {}),
    "B  4h":                         ("4h", {}),
    "C  1h  + trend EMA200":         ("1h", {"trend_period": 200}),
    "D  1h  + trailing stop":        ("1h", {"trail_mult": 2.0}),
    "E  4h  + trend EMA200":         ("4h", {"trend_period": 200}),
    "F  4h  + trailing stop":        ("4h", {"trail_mult": 2.0}),
    "G  4h  + trend + trailing":     ("4h", {"trend_period": 200, "trail_mult": 2.0}),
}


def load(symbol, tf, refresh):
    path = DATA_DIR / f"{symbol.replace('/', '')}_{tf}_{DAYS}d.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="datetime", parse_dates=True)
    df = fetch_ohlcv(symbol, tf, DAYS)
    df.to_csv(path)
    return df


def run_one(job):
    name, period, symbol, df, params = job
    if len(df) < 300:
        return None
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(EmaRsiStrategy, **params)
    cerebro.broker.setcash(config.STARTING_CASH)
    cerebro.broker.setcommission(commission=config.FEE_RATE)
    cerebro.broker.set_slippage_perc(0.0005)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="t")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
    s = cerebro.run()[0]
    t = s.analyzers.t.get_analysis()
    return {"variant": name, "period": period, "symbol": symbol,
            "ret": (cerebro.broker.getvalue() / config.STARTING_CASH - 1) * 100,
            "hold": (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100,
            "trades": t.get("total", {}).get("closed", 0),
            "won": t.get("won", {}).get("total", 0),
            "dd": s.analyzers.dd.get_analysis()["max"]["drawdown"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    symbols = pick_symbols()
    data = {}
    for tf in sorted({tf for tf, _ in VARIANTS.values()}):
        for sym in symbols:
            df = load(sym, tf, args.refresh)
            mid = df.index[0] + (df.index[-1] - df.index[0]) / 2
            data[(sym, tf)] = {"Year 1": df[df.index < mid], "Year 2": df[df.index >= mid]}
        print(f"{tf} data ready for {len(symbols)} coins")
    first = data[(symbols[0], "1h")]
    print(f"Year 1: {first['Year 1'].index[0]:%Y-%m-%d} -> {first['Year 1'].index[-1]:%Y-%m-%d}   "
          f"Year 2: {first['Year 2'].index[0]:%Y-%m-%d} -> {first['Year 2'].index[-1]:%Y-%m-%d}\n")

    jobs = [(name, period, sym, data[(sym, tf)][period], params)
            for name, (tf, params) in VARIANTS.items()
            for sym in symbols for period in ("Year 1", "Year 2")]
    with ProcessPoolExecutor() as pool:
        results = [r for r in pool.map(run_one, jobs, chunksize=4) if r]
    pd.DataFrame(results).to_csv(Path(__file__).parent / "compare_results.csv", index=False)

    for period in ("Year 1", "Year 2"):
        rows = [r for r in results if r["period"] == period]
        hold = statistics.mean(r["hold"] for r in rows if r["variant"] == next(iter(VARIANTS)))
        print(f"=== {period}  (buy & hold average: {hold:+.1f}%) ===")
        print(f"{'Variant':<28}{'Avg ret':>9}{'Median':>9}{'Profit':>8}{'Trades':>8}{'Win %':>7}{'Avg DD':>8}")
        for name in VARIANTS:
            v = [r for r in rows if r["variant"] == name]
            trades, won = sum(r["trades"] for r in v), sum(r["won"] for r in v)
            print(f"{name:<28}{statistics.mean(r['ret'] for r in v):>8.1f}%"
                  f"{statistics.median(r['ret'] for r in v):>8.1f}%"
                  f"{sum(r['ret'] > 0 for r in v):>5}/{len(v):<2}"
                  f"{trades / len(v):>8.0f}{(won / trades * 100 if trades else 0):>6.1f}%"
                  f"{statistics.mean(r['dd'] for r in v):>7.1f}%")
        print()


if __name__ == "__main__":
    main()
