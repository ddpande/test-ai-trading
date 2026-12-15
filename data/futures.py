"""Binance USDT-M futures (perpetual) market data - public, no API key needed."""
import sys
import time
from pathlib import Path

import ccxt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

FUT_DIR = Path(__file__).resolve().parent / "futures"
FUT_DIR.mkdir(exist_ok=True)


def futures_exchange() -> ccxt.binanceusdm:
    return ccxt.binanceusdm({"enableRateLimit": True})


def pick_futures_symbols(ex=None, top_n: int | None = 50, min_quote_volume: float = 20e6) -> list[str]:
    """All active USDT perpetuals with at least `min_quote_volume` 24h volume, most traded first.
    top_n=None returns every coin that passes the volume filter."""
    ex = ex or futures_exchange()
    ex.load_markets()
    tickers = ex.fetch_tickers()
    ranked = []
    for sym, t in tickers.items():
        m = ex.markets.get(sym)
        if not m or not m.get("swap") or not m.get("linear") or not m.get("active"):
            continue
        if m["quote"] != "USDT" or m["settle"] != "USDT":
            continue
        if m["base"] in config.EXCLUDE_BASES:
            continue
        if m["info"].get("underlyingType") != "COIN":   # skip stocks, ETFs, gold, oil ...
            continue
        vol = t.get("quoteVolume") or 0
        if vol >= min_quote_volume:
            ranked.append((vol, sym))
    ranked.sort(reverse=True)
    syms = [s for _, s in ranked]
    return syms[:top_n] if top_n else syms


def fetch_futures_ohlcv(symbol: str, timeframe: str, days: int, ex=None) -> pd.DataFrame:
    ex = ex or futures_exchange()
    since = ex.milliseconds() - days * 86_400_000
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    rows = []
    while True:
        for attempt in range(5):                       # Binance sometimes times out: retry
            try:
                batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
                break
            except (ccxt.RequestTimeout, ccxt.NetworkError):
                if attempt == 4:
                    raise
                time.sleep(3 * (attempt + 1))
        if not batch:
            break
        rows.extend(batch)
        since = batch[-1][0] + 1
        if batch[-1][0] >= ex.milliseconds() - 2 * tf_ms:   # reached the present
            break
        time.sleep(ex.rateLimit / 1000)
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.set_index("datetime").drop(columns="timestamp")


def load_futures(symbol: str, timeframe: str = "1h", days: int = 730, refresh: bool = False,
                 ex=None) -> pd.DataFrame:
    name = symbol.split(":")[0].replace("/", "")
    path = FUT_DIR / f"{name}_{timeframe}_{days}d.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="datetime", parse_dates=True)
    df = fetch_futures_ohlcv(symbol, timeframe, days, ex)
    df.to_csv(path)
    return df


def fetch_flow(symbol: str, timeframe: str, days: int, ex=None) -> pd.DataFrame:
    """Raw klines with order-flow columns ccxt drops: number of trades and taker-buy volume."""
    ex = ex or futures_exchange()
    ex.load_markets()
    mid = ex.market(symbol)["id"]
    start = ex.milliseconds() - days * 86_400_000
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    rows = []
    while True:
        batch = ex.fapiPublicGetKlines({"symbol": mid, "interval": timeframe,
                                        "startTime": start, "limit": 1500})
        if not batch:
            break
        rows.extend(batch)
        start = int(batch[-1][0]) + 1
        if int(batch[-1][0]) >= ex.milliseconds() - 2 * tf_ms:
            break
        time.sleep(ex.rateLimit / 1000)
    df = pd.DataFrame(rows).iloc[:, [0, 8, 9, 5]]
    df.columns = ["timestamp", "trades", "taker_buy", "volume_raw"]
    df = df.astype(float).drop_duplicates("timestamp")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.set_index("datetime")[["trades", "taker_buy"]]


def fetch_funding(symbol: str, days: int, ex=None) -> pd.Series:
    """Funding rate history (settled every 8h on most coins)."""
    ex = ex or futures_exchange()
    since = ex.milliseconds() - days * 86_400_000
    out = []
    while True:
        batch = ex.fetch_funding_rate_history(symbol, since=since, limit=1000)
        if not batch:
            break
        out.extend(batch)
        since = batch[-1]["timestamp"] + 1
        if len(batch) < 1000:
            break
        time.sleep(ex.rateLimit / 1000)
    s = pd.Series({pd.to_datetime(x["timestamp"], unit="ms"): x["fundingRate"] for x in out},
                  name="funding", dtype=float)
    return s[~s.index.duplicated()].sort_index()


def load_extras(symbol: str, timeframe: str = "1h", days: int = 730, refresh: bool = False,
                ex=None) -> pd.DataFrame:
    """Order flow + funding, aligned to the candles. Funding is forward-filled from each settlement."""
    name = symbol.split(":")[0].replace("/", "")
    path = FUT_DIR / f"{name}_{timeframe}_{days}d_extras.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="datetime", parse_dates=True)
    flow = fetch_flow(symbol, timeframe, days, ex)
    fund = fetch_funding(symbol, days, ex)
    df = flow.join(fund.reindex(flow.index.union(fund.index)).ffill().reindex(flow.index))
    df.to_csv(path)
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras", action="store_true", help="download funding + order flow too")
    ap.add_argument("--timeframe", default="1h")
    args = ap.parse_args()
    if args.timeframe != "1h":
        ex = futures_exchange()
        ex.load_markets()
        by_id = {m["id"]: s for s, m in ex.markets.items() if m.get("swap") and m.get("linear")}
        for n in sorted(p.name.split("_")[0] for p in FUT_DIR.glob("*_1h_730d.csv")):
            df = load_futures(by_id[n], args.timeframe, ex=ex)
            print(f"{n:<14} {len(df):>6} candles from {df.index[0]:%Y-%m-%d}", flush=True)
        raise SystemExit
    if args.extras:
        ex = futures_exchange()
        names = [p.name.split("_")[0] for p in FUT_DIR.glob("*_1h_730d.csv")]
        ex.load_markets()
        by_id = {m["id"]: s for s, m in ex.markets.items() if m.get("swap") and m.get("linear")}
        for n in names:
            df = load_extras(by_id[n], ex=ex)
            print(f"{n:<14} {len(df):>6} rows, funding known for {df.funding.notna().mean() * 100:.0f}%", flush=True)
        raise SystemExit
    ex = futures_exchange()
    syms = pick_futures_symbols(ex)
    print(f"{len(syms)} coins:", ", ".join(s.split("/")[0] for s in syms))
    for s in syms:
        df = load_futures(s, ex=ex)
        print(f"{s:<22} {len(df):>6} candles from {df.index[0]:%Y-%m-%d}", flush=True)
