"""Pick which coins to trade."""
import sys
from pathlib import Path

import ccxt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")


def pick_symbols(trading_exchange=None) -> list[str]:
    """Return the symbols to trade.

    With SYMBOLS = "AUTO": rank real Binance USDT pairs by 24h volume (public data),
    drop stablecoins/fiat/leveraged tokens, keep the TOP_N. If a trading exchange is
    given (e.g. the testnet), keep only pairs that exist there too.
    """
    if config.SYMBOLS != "AUTO":
        symbols = list(config.SYMBOLS)
    else:
        public = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})
        public.load_markets()
        tickers = public.fetch_tickers()
        ranked = []
        for sym, t in tickers.items():
            m = public.markets.get(sym)
            if not m or not m.get("spot") or not m.get("active") or m["quote"] != config.QUOTE:
                continue
            base = m["base"]
            if base in config.EXCLUDE_BASES or base.endswith(LEVERAGED_SUFFIXES):
                continue
            last, high, low = t.get("last"), t.get("high"), t.get("low")
            if last and high and low and 0.97 < last < 1.03 and high / low < 1.01:
                continue  # a stablecoin not in the list: pinned at ~$1, never moves

            ranked.append((t.get("quoteVolume") or 0, sym))
        ranked.sort(reverse=True)
        symbols = [s for _, s in ranked]

    if trading_exchange is not None:
        symbols = [s for s in symbols
                   if s in trading_exchange.markets and trading_exchange.markets[s].get("active")]
    return symbols[:config.TOP_N] if config.SYMBOLS == "AUTO" else symbols


if __name__ == "__main__":
    for s in pick_symbols():
        print(s)
