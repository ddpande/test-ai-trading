"""Download historical candles from Binance (public data, no API key needed)."""
import sys
import time
from pathlib import Path

import ccxt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent


def fetch_ohlcv(symbol: str, timeframe: str = config.TIMEFRAME,
                days: int = config.BACKTEST_DAYS) -> pd.DataFrame:
    exchange = ccxt.binance({"enableRateLimit": True})
    since = exchange.milliseconds() - days * 24 * 60 * 60 * 1000
    rows = []
    while True:
        batch = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        since = batch[-1][0] + 1
        if len(batch) < 1000:
            break
        time.sleep(exchange.rateLimit / 1000)

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.set_index("datetime").drop(columns="timestamp")


def csv_path(symbol: str, timeframe: str = config.TIMEFRAME) -> Path:
    return DATA_DIR / f"{symbol.replace('/', '')}_{timeframe}.csv"


if __name__ == "__main__":
    from data.universe import pick_symbols
    for sym in pick_symbols():
        df = fetch_ohlcv(sym)
        path = csv_path(sym)
        df.to_csv(path)
        print(f"Saved {len(df)} candles {df.index[0]} -> {df.index[-1]} to {path}")
