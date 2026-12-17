"""Futures PAPER trader (local simulation): Supertrend(14, 3.5) on 1h candles (settings in config.py), long and short.

No exchange account and no API keys: prices and candles come from Binance's PUBLIC futures
market data, and every order is simulated on this PC. It cannot place real orders.

Simulation (same costs as the backtest):
  - market fills at the current price +/- 0.05% slippage, plus a 0.05% taker fee
  - stop-loss checked every minute against the 1-minute candles' high/low since the last check
    (a gap through the stop fills at the candle's open, i.e. worse than the stop)
  - funding is charged/paid every 8h (00:00, 08:00, 16:00 UTC) at the coin's real funding rate
  - isolated margin at FUT_LEVERAGE x: margin = position value / leverage

Every closed 1h candle (checked at hh:00:05):
  - a position whose Supertrend flipped against it is closed (and may reverse at once)
  - a position older than FUT_MAX_HOURS is closed
  - a coin whose Supertrend just flipped opens a LONG (flip up) or SHORT (flip down)

    python execution/futures_paper_trader.py          # run continuously
    python execution/futures_paper_trader.py --once   # one check, then exit
    python execution/futures_paper_trader.py --reset  # start over with a fresh paper account
"""
import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from data.futures import pick_futures_symbols  # noqa: E402
from strategy.popular import atr, supertrend  # noqa: E402

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
STATE_FILE = LOG_DIR / "futures_state.json"
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / "futures_trader.log", encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger("futures")
TF_SEC = 3600
FEE = 0.0005           # taker fee per side
SLIP = 0.0005          # slippage per side


# ---------------------------------------------------------------- market data (public, no keys)
def make_exchange() -> ccxt.binanceusdm:
    ex = ccxt.binanceusdm({"enableRateLimit": True})        # no apiKey: can only read public data
    ex.load_markets()
    log.info("Using Binance PUBLIC futures prices - orders are simulated locally (no account, no keys).")
    return ex


def closed_candles(ex, symbol: str, limit: int = 500) -> pd.DataFrame:
    rows = ex.fetch_ohlcv(symbol, config.FUT_TIMEFRAME, limit=limit)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df.ts, unit="ms")
    df = df.set_index("datetime").drop(columns="ts")
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    return df[df.index + pd.Timedelta(seconds=TF_SEC) <= now]


def last_prices(ex, symbols) -> dict:
    if not symbols:
        return {}
    t = ex.fetch_tickers(list(symbols))
    return {s: float(v["last"]) for s, v in t.items() if v.get("last")}


# ---------------------------------------------------------------- paper account
def load_state(reset: bool = False) -> dict:
    s = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() and not reset else {}
    s.setdefault("balance", config.FUT_START_EQUITY)        # realized cash (incl. fees, funding)
    s.setdefault("start_equity", config.FUT_START_EQUITY)
    s.setdefault("positions", {})
    s.setdefault("trades", [])
    s.setdefault("equity_history", [])
    s.setdefault("symbols", [])
    s.setdefault("fees_paid", 0.0)
    s.setdefault("funding_paid", 0.0)
    return s


def save_state(state: dict) -> None:
    state["heartbeat"] = time.time()
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE_FILE)


def upnl(pos: dict, price: float) -> float:
    return pos["dir"] * (price - pos["entry"]) * pos["amount"]


def equity(state: dict) -> float:
    return state["balance"] + sum(upnl(p, p.get("mark", p["entry"])) for p in state["positions"].values())


def free_margin(state: dict) -> float:
    used = sum(p["entry"] * p["amount"] / config.FUT_LEVERAGE for p in state["positions"].values())
    return equity(state) - used


def close_position(state: dict, symbol: str, price: float, reason: str, slippage: bool = True) -> None:
    pos = state["positions"].pop(symbol)
    d = pos["dir"]
    fill = price * (1 - d * SLIP) if slippage else price           # closing a long sells lower
    fee = FEE * fill * pos["amount"]
    gross = d * (fill - pos["entry"]) * pos["amount"]
    state["balance"] += gross - fee
    state["fees_paid"] += fee
    pnl = gross - fee - pos["entry_fee"] + pos.get("funding", 0.0)   # whole trade, incl. entry fee + funding
    r = pnl / pos["risk_usdt"] if pos["risk_usdt"] else 0
    state["trades"].append({"symbol": symbol, "dir": "LONG" if d == 1 else "SHORT", "entry": pos["entry"],
                            "exit": fill, "amount": pos["amount"], "pnl": round(pnl, 2), "R": round(r, 2),
                            "reason": reason, "opened": pos["opened_at"], "closed": time.time()})
    log.info(f"CLOSE {'LONG' if d == 1 else 'SHORT'} {pos['amount']:g} {symbol} ({reason}) at {fill:.6g} "
             f"| PnL {pnl:+.2f} USDT ({r:+.2f}R)")


def open_position(ex, state: dict, symbol: str, d: int, price: float, a: float) -> None:
    eq = equity(state)
    dist = config.FUT_STOP_ATR * a
    amount = eq * config.FUT_RISK_PER_TRADE / dist
    slots = max(1, config.FUT_MAX_OPEN_POSITIONS - len(state["positions"]))
    amount = min(amount, max(0.0, free_margin(state)) * 0.9 / slots * config.FUT_LEVERAGE / price)
    amount = float(ex.amount_to_precision(symbol, amount))
    m = ex.market(symbol)
    min_amt = (m["limits"]["amount"] or {}).get("min") or 0
    min_cost = (m["limits"]["cost"] or {}).get("min") or 5
    if amount <= 0 or amount < min_amt or amount * price < min_cost:
        log.info(f"{symbol} skipped: size {amount} below the exchange minimum")
        return
    fill = price * (1 + d * SLIP)                                   # opening a long buys higher
    fee = FEE * fill * amount
    state["balance"] -= fee
    state["fees_paid"] += fee
    stop = fill - d * dist
    state["positions"][symbol] = {
        "dir": d, "amount": amount, "entry": fill, "stop": stop, "entry_fee": fee, "funding": 0.0,
        "risk_usdt": round(amount * dist, 2), "opened_at": time.time(), "last_check": time.time(),
        "mark": fill, "upnl": 0.0, "liq": fill * (1 - d / config.FUT_LEVERAGE),
    }
    log.info(f"OPEN {'LONG' if d == 1 else 'SHORT'} {amount:g} {symbol} at {fill:.6g} | stop {stop:.6g} "
             f"| risk {amount * dist:.2f} USDT | margin {fill * amount / config.FUT_LEVERAGE:.0f} USDT "
             f"({config.FUT_LEVERAGE}x)")


# ---------------------------------------------------------------- checks
def check_stops(ex, state: dict) -> None:
    """Did the price touch a stop since the last check? Uses 1-minute candles' high/low."""
    for symbol in list(state["positions"]):
        pos = state["positions"][symbol]
        since = int((pos["last_check"] - 60) * 1000)
        try:
            bars = ex.fetch_ohlcv(symbol, "1m", since=since, limit=1000)
        except Exception as e:  # noqa: BLE001
            log.warning(f"{symbol} 1m candles failed: {e}")
            continue
        for ts, o, h, l, c, _ in bars:
            if ts / 1000 + 60 <= pos["last_check"] - 60:
                continue
            hit = (l <= pos["stop"]) if pos["dir"] == 1 else (h >= pos["stop"])
            if hit:
                gap = (o < pos["stop"]) if pos["dir"] == 1 else (o > pos["stop"])
                close_position(state, symbol, o if gap else pos["stop"], "stop-loss hit")
                break
        else:
            pos["last_check"] = time.time()


def charge_funding(ex, state: dict) -> None:
    """At each 8h funding time, longs pay shorts (positive rate) or the reverse."""
    slot = int(time.time() // (8 * 3600))
    if state.get("funding_slot") == slot:
        return
    first_run = "funding_slot" not in state
    state["funding_slot"] = slot
    if first_run:
        return
    for symbol, pos in state["positions"].items():
        if pos["opened_at"] > slot * 8 * 3600:
            continue                                             # opened after this funding time
        try:
            rate = float(ex.fetch_funding_rate(symbol)["fundingRate"] or 0)   # rate just settled (approx.)
        except Exception as e:  # noqa: BLE001
            log.warning(f"{symbol} funding rate failed: {e}")
            continue
        pay = -pos["dir"] * rate * pos.get("mark", pos["entry"]) * pos["amount"]
        state["balance"] += pay
        state["funding_paid"] -= pay
        pos["funding"] = pos.get("funding", 0.0) + pay
        log.info(f"{symbol} funding {rate:+.4%}: {pay:+.2f} USDT")


def update_marks(ex, state: dict) -> None:
    try:
        px = last_prices(ex, state["positions"])
    except Exception as e:  # noqa: BLE001
        log.warning(f"price refresh failed: {e}")
        return
    for s, p in state["positions"].items():
        if s in px:
            p["mark"], p["upnl"] = px[s], round(upnl(p, px[s]), 2)


def candle_step(ex, state: dict) -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if state.get("symbols_day") != today or not state["symbols"]:
        state["symbols"] = pick_futures_symbols(ex, top_n=config.FUT_TOP_N,
                                                min_quote_volume=config.FUT_MIN_QUOTE_VOLUME)
        state["symbols_day"] = today
        log.info(f"Watching {len(state['symbols'])} coins: " + ", ".join(s.split("/")[0] for s in state["symbols"]))
    check_stops(ex, state)
    update_marks(ex, state)
    if state.get("day") != today:
        state["day"], state["day_start_equity"] = today, equity(state)

    signals = {}
    for symbol in set(state["symbols"]) | set(state["positions"]):
        try:
            df = closed_candles(ex, symbol)
            if len(df) < 250:
                continue
            up, dn, _, _ = supertrend(df, config.FUT_ST_PERIOD, config.FUT_ST_MULT)
            signals[symbol] = (1 if up.iloc[-1] else -1 if dn.iloc[-1] else 0, float(atr(df, 14).iloc[-1]))
        except Exception as e:  # noqa: BLE001
            log.warning(f"{symbol} candles failed: {e}")
    prices = last_prices(ex, [s for s, v in signals.items() if v[0] != 0] + list(state["positions"]))

    for symbol in list(state["positions"]):
        pos = state["positions"][symbol]
        if symbol not in prices:
            continue
        if signals.get(symbol, (0,))[0] == -pos["dir"]:
            close_position(state, symbol, prices[symbol], "Supertrend flipped")
        elif time.time() - pos["opened_at"] >= config.FUT_MAX_HOURS * 3600:
            close_position(state, symbol, prices[symbol], "time limit")

    blocked = equity(state) < state["day_start_equity"] * (1 - config.FUT_MAX_DAILY_LOSS)
    if blocked:
        log.info("Daily loss limit reached - no new trades today.")
    flips = [(s, v) for s, v in signals.items() if v[0] != 0 and s in state["symbols"]]
    for symbol, (d, a) in flips:
        if blocked or len(state["positions"]) >= config.FUT_MAX_OPEN_POSITIONS:
            break
        if symbol in state["positions"] or symbol not in prices or not a or a != a:
            continue
        open_position(ex, state, symbol, d, prices[symbol], a)

    eq = equity(state)
    state["equity_history"].append([int(time.time()), round(eq, 2)])
    state["equity_history"] = state["equity_history"][-2000:]
    log.info(f"equity {eq:.2f} USDT | day {eq / state['day_start_equity'] - 1:+.2%} | flips this candle: "
             f"{len(flips)} | open: " + (", ".join(f"{s.split('/')[0]} {'L' if p['dir'] == 1 else 'S'}"
                                                   for s, p in state["positions"].items()) or "none"))


def minute_step(ex, state: dict) -> None:
    check_stops(ex, state)
    charge_funding(ex, state)
    update_marks(ex, state)
    state["equity"], state["free"] = round(equity(state), 2), round(free_margin(state), 2)
    save_state(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--reset", action="store_true", help="start a fresh paper account")
    args = ap.parse_args()
    log.info(f"Strategy: Supertrend({config.FUT_ST_PERIOD}, {config.FUT_ST_MULT}) {config.FUT_TIMEFRAME}, long+short, "
             f"stop {config.FUT_STOP_ATR} ATR, max {config.FUT_MAX_HOURS}h | risk {config.FUT_RISK_PER_TRADE:.2%}, "
             f"{config.FUT_LEVERAGE}x, max {config.FUT_MAX_OPEN_POSITIONS} positions | LOCAL PAPER")
    ex = make_exchange()
    state = load_state(args.reset)
    state["mode"] = "local paper"
    state["config"] = {k: getattr(config, k) for k in dir(config) if k.startswith("FUT_")}
    candle_step(ex, state)
    minute_step(ex, state)
    if args.once:
        return
    last_candle = int(time.time() // TF_SEC)
    log.info("Running. New signals at every hour close (hh:00:05), stop-loss checks every 60s.")
    while True:
        time.sleep(60 - time.time() % 60 + 5)
        try:
            now_candle = int((time.time() - 5) // TF_SEC)
            if now_candle != last_candle:
                last_candle = now_candle
                candle_step(ex, state)
            minute_step(ex, state)
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
            log.warning(f"network problem, retrying next minute: {e}")
        except Exception as e:  # noqa: BLE001
            log.exception(f"unexpected error: {e}")


if __name__ == "__main__":
    main()
