"""Run the strategy on historical Binance data with backtrader, for every coin.

Each coin is tested on its own with STARTING_CASH, so you can see which coins the
strategy works on and which it doesn't.

Usage:
    python backtest/run_backtest.py                    # all coins from data/universe.py
    python backtest/run_backtest.py --symbols BTC/USDT ETH/USDT
    python backtest/run_backtest.py --refresh          # re-download data
    python backtest/run_backtest.py --symbols SOL/USDT --verbose --plot
"""
import argparse
import sys
from pathlib import Path

import backtrader as bt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from data.fetch import csv_path, fetch_ohlcv  # noqa: E402
from data.universe import pick_symbols  # noqa: E402
from strategy.alternatives import MeanReversion  # noqa: E402

TF_SECONDS = {"5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}


def live_params(btc_filter: bool = config.BTC_FILTER) -> dict:
    """The live bot's strategy, from config.py (the time limit is converted to candles)."""
    return dict(
        rsi_period=config.DIP_RSI_PERIOD, rsi_entry=config.DIP_RSI_ENTRY, trend_period=0,
        indicator_exit=False, target_mult=config.DIP_TARGET_ATR, stop_mult=config.DIP_STOP_ATR,
        max_bars=config.DIP_MAX_HOURS * 3600 // TF_SECONDS[config.TIMEFRAME],
        regime=btc_filter, regime_period=config.BTC_FILTER_EMA,
        min_target_pct=config.MIN_TARGET_PCT, max_stop_pct=config.MAX_STOP_PCT,
    )


LIVE_PARAMS = live_params()


def load_data(symbol: str, refresh: bool) -> pd.DataFrame:
    path = csv_path(symbol, config.TIMEFRAME)
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="datetime", parse_dates=True)
    df = fetch_ohlcv(symbol, config.TIMEFRAME)
    df.to_csv(path)
    return df


def backtest(df: pd.DataFrame, btc: pd.DataFrame, verbose: bool, plot: bool,
             trade_from=None) -> dict:
    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.adddata(bt.feeds.PandasData(dataname=btc))   # BTC market filter
    cerebro.addstrategy(MeanReversion, **LIVE_PARAMS, trade_from=trade_from, verbose=verbose)
    cerebro.broker.setcash(config.STARTING_CASH)
    cerebro.broker.setcommission(commission=config.FEE_RATE)
    cerebro.broker.set_slippage_perc(0.0005)  # 0.05% slippage per fill
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")

    strat = cerebro.run()[0]
    if plot:
        try:
            cerebro.plot(style="candlestick")
        except ImportError:
            print('  (--plot needs matplotlib: pip install "matplotlib==3.7.5", Python 3.12 or older)')
    t = strat.analyzers.trades.get_analysis()
    closed = t.get("total", {}).get("closed", 0)
    won = t.get("won", {}).get("total", 0)
    return {
        "final": cerebro.broker.getvalue(),
        "ret": (cerebro.broker.getvalue() / config.STARTING_CASH - 1) * 100,
        "hold": (df["close"].iloc[-1] / df.loc[df.index >= (trade_from or df.index[0]), "close"].iloc[0] - 1) * 100,
        "trades": closed,
        "win": won / closed * 100 if closed else 0.0,
        "dd": strat.analyzers.dd.get_analysis()["max"]["drawdown"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", help="coins to test, e.g. BTC/USDT ETH/USDT")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="list every trade")
    ap.add_argument("--start", help="first day to trade, e.g. 2026-01-01")
    ap.add_argument("--end", help="last day (exclusive), e.g. 2027-01-01")
    ap.add_argument("--timeframe", choices=list(TF_SECONDS), help="override config.TIMEFRAME")
    ap.add_argument("--no-btc-filter", action="store_true", help="test without the BTC filter")
    args = ap.parse_args()

    global LIVE_PARAMS
    if args.timeframe:
        config.TIMEFRAME = args.timeframe
    LIVE_PARAMS = live_params(config.BTC_FILTER and not args.no_btc_filter)

    start = pd.Timestamp(args.start) if args.start else None
    end = pd.Timestamp(args.end) if args.end else None
    if start is not None:
        from backtest.compare import load as load_2y   # 2-year cache, so indicators can warm up
        loader = lambda s: load_2y(s, config.TIMEFRAME, args.refresh)  # noqa: E731
    else:
        loader = lambda s: load_data(s, args.refresh)  # noqa: E731

    def window(df):
        if start is not None:
            df = df[df.index >= start - pd.Timedelta(days=30)]   # 30 days of warm-up, no trading
        if end is not None:
            df = df[df.index < end]
        return df

    symbols = args.symbols or pick_symbols()
    period = f"{args.start or 'last ' + str(config.BACKTEST_DAYS) + ' days'}{' to ' + args.end if args.end else ''}"
    print(f"Backtesting {len(symbols)} coins, {config.TIMEFRAME} candles, {period}, "
          f"{config.STARTING_CASH:,} USDT each\n")
    print(f"{'Coin':<12}{'Strategy':>10}{'Buy&Hold':>10}{'Trades':>8}{'Win %':>8}{'MaxDD':>8}")
    print("-" * 56)

    btc = window(loader("BTC/USDT"))
    results = []
    for sym in symbols:
        try:
            df = window(loader(sym))
            if len(df) < config.BTC_FILTER_EMA * 2:
                print(f"{sym:<12} not enough history ({len(df)} candles), skipped")
                continue
            if args.verbose:
                print(f"{sym} trades:")
            r = backtest(df, btc, args.verbose, args.plot, trade_from=start)
        except Exception as e:  # one bad coin shouldn't stop the others
            print(f"{sym:<12} error: {e}")
            continue
        results.append(r)
        print(f"{sym:<12}{r['ret']:>9.1f}%{r['hold']:>9.1f}%{r['trades']:>8}"
              f"{r['win']:>7.1f}%{r['dd']:>7.1f}%")

    if results:
        n = len(results)
        print("-" * 56)
        print(f"{'AVERAGE':<12}{sum(r['ret'] for r in results) / n:>9.1f}%"
              f"{sum(r['hold'] for r in results) / n:>9.1f}%"
              f"{sum(r['trades'] for r in results) / n:>8.0f}"
              f"{sum(r['win'] for r in results) / n:>7.1f}%"
              f"{sum(r['dd'] for r in results) / n:>7.1f}%")
        print(f"\nProfitable on {sum(r['ret'] > 0 for r in results)} of {n} coins; "
              f"beat buy & hold on {sum(r['ret'] > r['hold'] for r in results)} of {n}.")


if __name__ == "__main__":
    main()
