"""Read-only monitoring dashboard for the paper trader.

    python dashboard/app.py      ->  open http://127.0.0.1:8050

It reads logs/state.json and logs/trader.log, and fetches prices from the Binance testnet's
public API. It needs no API keys and cannot place or cancel orders.
"""
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import ccxt
import pandas as pd
from flask import Flask, Response, jsonify, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from strategy.popular import supertrend_line  # noqa: E402
from strategy.signals import add_indicators  # noqa: E402

LOG_FILE = ROOT / "logs" / "trader.log"
STATE_FILE = ROOT / "logs" / "state.json"
HERE = Path(__file__).resolve().parent

app = Flask(__name__)

# Public (no key) client for the same testnet the bot trades on, so prices match.
public = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})
public.set_sandbox_mode(True)

LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ (\w+) (.*)$")
EQUITY = re.compile(r"equity ([\d.]+) USDT \| day PnL ([+-]?[\d.]+)%")
BUY = re.compile(r"^BUY ([\d.e-]+) (\S+) avg ([\d.e-]+)")
SELL = re.compile(r"^SELL ([\d.e-]+) (\S+) \((.+?)\) avg (\S+)")
STOP_HIT = re.compile(r"^(\S+) stop-loss was hit at (\S+)")
SLEEP = re.compile(r"^Sleeping (\d+) s")

_signal_cache = {"time": 0, "data": [], "marker": None}
_lock = threading.Lock()


def read_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"positions": {}, "symbols": []}


def parse_log():
    """Return (equity points, trades, last lines, bot status)."""
    if not LOG_FILE.exists():
        return [], [], [], {"running": False, "detail": "no log yet"}
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()

    equity, trades, open_buys = [], [], {}
    last_sleep_until, last_time = None, None
    for raw in lines:
        m = LINE.match(raw)
        if not m:
            continue
        ts, msg = m.group(1), m.group(3)
        t = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
        last_time = t
        if e := EQUITY.search(msg):
            equity.append({"t": ts, "equity": float(e.group(1))})
        elif b := BUY.match(msg):
            amt, sym, avg = float(b.group(1)), b.group(2), float(b.group(3))
            open_buys[sym] = {"amount": amt, "price": avg, "time": ts}
            trades.append({"time": ts, "symbol": sym, "side": "BUY", "amount": amt,
                           "price": avg, "reason": "signal", "pnl": None})
        elif s := SELL.match(msg):
            amt, sym, reason = float(s.group(1)), s.group(2), s.group(3)
            avg = float(s.group(4)) if s.group(4) not in ("None", "") else None
            trades.append(_close(open_buys, ts, sym, amt, avg, reason))
        elif h := STOP_HIT.match(msg):
            sym = h.group(1)
            avg = float(h.group(2)) if h.group(2) != "None" else None
            amt = open_buys.get(sym, {}).get("amount", 0)
            trades.append(_close(open_buys, ts, sym, amt, avg, "stop-loss"))
        elif sl := SLEEP.match(msg):
            last_sleep_until = t + timedelta(seconds=int(sl.group(1)))

    now = datetime.now()
    heartbeat = read_state().get("heartbeat")
    if heartbeat:   # the bot writes a heartbeat every minute
        ago = time.time() - heartbeat
        if ago < 180:
            return equity, trades, lines[-80:], {"running": True, "detail": f"last check {int(ago)}s ago"}
        return equity, trades, lines[-80:], {
            "running": False, "detail": f"last activity {datetime.fromtimestamp(heartbeat):%Y-%m-%d %H:%M}"}
    if last_sleep_until and now <= last_sleep_until + timedelta(minutes=3):
        status = {"running": True, "detail": f"next check {last_sleep_until:%H:%M:%S}"}
    else:
        status = {"running": False,
                  "detail": f"last activity {last_time:%Y-%m-%d %H:%M}" if last_time else "never ran"}
    return equity, trades, lines[-80:], status


def _close(open_buys, ts, sym, amt, avg, reason):
    buy = open_buys.pop(sym, None)
    pnl = None
    if buy and avg:
        gross = (avg - buy["price"]) * amt
        fees = (avg + buy["price"]) * amt * config.FEE_RATE
        pnl = gross - fees
    return {"time": ts, "symbol": sym, "side": "SELL", "amount": amt,
            "price": avg, "reason": reason, "pnl": pnl}


def coin_signal(symbol: str) -> dict:
    try:
        rows = public.fetch_ohlcv(symbol, config.TIMEFRAME, limit=200)
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = add_indicators(df.iloc[:-1])
        last = df.iloc[-1]
        gap = (last.ema_fast / last.ema_slow - 1) * 100
        return {"symbol": symbol, "price": float(last.close), "rsi": round(float(last.rsi), 1),
                "ema_gap": round(float(gap), 2),
                "trend": "up" if gap > 0 else "down",
                "spark": [round(float(x), 8) for x in df["close"].tail(48)]}
    except Exception as e:  # noqa: BLE001
        return {"symbol": symbol, "error": str(e)[:80]}


def signals(symbols, marker):
    """Indicators per coin. Recomputed every 2 minutes, or as soon as the bot logs a new candle."""
    with _lock:
        if time.time() - _signal_cache["time"] > 120 or marker != _signal_cache["marker"] or \
                {s["symbol"] for s in _signal_cache["data"]} != set(symbols):
            with ThreadPoolExecutor(max_workers=8) as pool:
                _signal_cache["data"] = list(pool.map(coin_signal, symbols))
            _signal_cache["time"] = time.time()
            _signal_cache["marker"] = marker
        return _signal_cache["data"]


def _files_signature():
    sig = []
    for f in (LOG_FILE, STATE_FILE):
        try:
            st = f.stat()
            sig.append((st.st_size, st.st_mtime_ns))
        except FileNotFoundError:
            sig.append(None)
    return sig


@app.get("/api/stream")
def stream():
    """Server-Sent Events: tells the page the moment the bot writes to its log or state."""
    def gen():
        last = _files_signature()
        idle = 0
        yield "retry: 3000\n\n"
        while True:
            time.sleep(1)
            now = _files_signature()
            if now != last:
                last, idle = now, 0
                yield "event: update\ndata: {}\n\n"
            else:
                idle += 1
                if idle >= 15:
                    idle = 0
                    yield ": keep-alive\n\n"
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


# ---------------------------------------------------------------- futures paper bot
FUT_STATE = ROOT / "logs" / "futures_state.json"
FUT_LOG = ROOT / "logs" / "futures_trader.log"


@app.get("/futures")
def futures_page():
    return send_from_directory(HERE, "futures.html")


@app.get("/api/futures")
def futures_status():
    state = {}
    if FUT_STATE.exists():
        try:
            state = json.loads(FUT_STATE.read_text())
        except json.JSONDecodeError:
            pass
    lines = FUT_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-80:] if FUT_LOG.exists() else []
    hb = state.get("heartbeat")
    trades = state.get("trades", [])
    wins = [t for t in trades if t["pnl"] > 0]
    return jsonify({
        "running": bool(hb and time.time() - hb < 180),
        "heartbeat": hb,
        "equity": state.get("equity"),
        "free": state.get("free"),
        "start_equity": state.get("start_equity"),
        "day_start_equity": state.get("day_start_equity"),
        "positions": state.get("positions", {}),
        "trades": trades[-50:][::-1],
        "n_trades": len(trades),
        "win_rate": len(wins) / len(trades) * 100 if trades else None,
        "realized": sum(t["pnl"] for t in trades),
        "sum_R": sum(t["R"] for t in trades),
        "equity_history": state.get("equity_history", [])[-1000:],
        "symbols": state.get("symbols", []),
        # settings in config.py now; bot_config = what the bot saved when it last started
        "config": {k: getattr(config, k) for k in dir(config) if k.startswith("FUT_")},
        "bot_config": state.get("config"),
        "log": lines,
    })


# ---------------------------------------------------------------- futures watchlist
_fut = {"ex": None, "time": 0, "data": [], "symbols": [], "sym_time": 0}
_fut_lock = threading.Lock()


def _fut_ex():
    if _fut["ex"] is None:
        _fut["ex"] = ccxt.binanceusdm({"enableRateLimit": True})   # public prices, same as the bot
        _fut["ex"].load_markets()
    return _fut["ex"]


def fut_coin(symbol: str) -> dict:
    """Supertrend state of one perpetual on its last closed candle."""
    try:
        ex = _fut_ex()
        rows = ex.fetch_ohlcv(symbol, config.FUT_TIMEFRAME, limit=300)
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).iloc[:-1]
        trend, line = supertrend_line(df, config.FUT_ST_PERIOD, config.FUT_ST_MULT)
        tr = trend.to_numpy()
        changed = (tr[1:] != tr[:-1]).nonzero()[0]
        bars = int(len(tr) - 1 - (changed[-1] + 1)) if len(changed) else None
        last, ln = float(df.close.iloc[-1]), float(line.iloc[-1])
        return {"symbol": symbol, "price": last, "trend": "up" if tr[-1] == 1 else "down",
                "line": ln, "line_gap": round((ln / last - 1) * 100, 2), "bars_since_flip": bars,
                "flip_now": bars == 0, "spark": [round(float(x), 8) for x in df.close.tail(48)]}
    except Exception as e:  # noqa: BLE001
        return {"symbol": symbol, "error": str(e)[:80]}


@app.get("/api/futures/watchlist")
def futures_watchlist():
    """Supertrend direction for every coin the futures bot watches. Recomputed every 2 minutes."""
    with _fut_lock:
        symbols = []
        try:
            symbols = json.loads(FUT_STATE.read_text()).get("symbols") or []
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not symbols:                       # bot has not run yet: pick the coins the same way it would
            if not _fut["symbols"] or time.time() - _fut["sym_time"] > 6 * 3600:
                from data.futures import pick_futures_symbols
                _fut["symbols"] = pick_futures_symbols(_fut_ex(), top_n=config.FUT_TOP_N,
                                                       min_quote_volume=config.FUT_MIN_QUOTE_VOLUME)
                _fut["sym_time"] = time.time()
            symbols = _fut["symbols"]
        if time.time() - _fut["time"] > 120 or {c["symbol"] for c in _fut["data"]} != set(symbols):
            with ThreadPoolExecutor(max_workers=8) as pool:
                data = list(pool.map(fut_coin, symbols))
            try:
                tick = _fut_ex().fetch_tickers(symbols)
                for c in data:
                    t = tick.get(c["symbol"]) or {}
                    c["change_24h"], c["last"] = t.get("percentage"), t.get("last")
            except Exception:  # noqa: BLE001
                pass
            _fut["data"], _fut["time"] = data, time.time()
        return jsonify({"coins": _fut["data"], "updated": _fut["time"]})


@app.get("/api/status")
def status():
    state = read_state()
    equity, trades, log_lines, bot = parse_log()
    positions = state.get("positions", {})

    prices = {}
    if positions:
        try:
            tick = public.fetch_tickers(list(positions))
            prices = {s: float(t["last"]) for s, t in tick.items() if t.get("last")}
        except ccxt.BaseError:
            pass

    pos_rows = []
    for sym, p in positions.items():
        price = prices.get(sym)
        pnl = (price - p["entry"]) * p["amount"] if price else None
        pos_rows.append({**p, "symbol": sym, "price": price, "pnl": pnl,
                         "pnl_pct": (price / p["entry"] - 1) * 100 if price else None})

    closed = [t for t in trades if t["side"] == "SELL" and t["pnl"] is not None]
    wins = [t for t in closed if t["pnl"] > 0]
    start_eq = equity[0]["equity"] if equity else None
    last_eq = equity[-1]["equity"] if equity else None

    return jsonify({
        "bot": bot,
        "config": {"timeframe": config.TIMEFRAME, "risk": config.RISK_PER_TRADE,
                   "max_open": config.MAX_OPEN_POSITIONS, "daily_loss": config.MAX_DAILY_LOSS,
                   "rsi_entry": config.DIP_RSI_ENTRY, "rsi_period": config.DIP_RSI_PERIOD,
                   "stop_mult": config.DIP_STOP_ATR, "target_mult": config.DIP_TARGET_ATR,
                   "max_hours": config.DIP_MAX_HOURS, "btc_filter": config.BTC_FILTER,
                   "btc_ema": config.BTC_FILTER_EMA, "strategy": config.SPOT_STRATEGY,
                   "st_period": config.SPOT_ST_PERIOD, "st_mult": config.SPOT_ST_MULT,
                   "st_stop": config.SPOT_ST_STOP_ATR, "st_hours": config.SPOT_ST_MAX_HOURS},
        "btc_filter": state.get("btc_filter"),
        "cash_usdt": state.get("cash_usdt"),
        "summary": {
            "equity": last_eq, "start_equity": start_eq,
            "total_pnl": (last_eq - start_eq) if start_eq else None,
            "day_start_equity": state.get("day_start_equity"),
            "open_positions": len(positions), "closed_trades": len(closed),
            "win_rate": len(wins) / len(closed) * 100 if closed else None,
            "realized_pnl": sum(t["pnl"] for t in closed),
        },
        "equity_curve": equity[-500:],
        "positions": pos_rows,
        "trades": list(reversed(trades))[:50],
        "watchlist": signals(state.get("symbols", []), equity[-1]["t"] if equity else None),
        "log": log_lines,
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this machine only (default); 0.0.0.0 = every device on your network")
    ap.add_argument("--port", type=int, default=8050)
    args = ap.parse_args()
    if args.host != "127.0.0.1":
        print("WARNING: the dashboard has no password. Only open it on a trusted home network,")
        print("         never to the internet (no port forwarding on your router).")
    print(f"Dashboard: http://{'<this-machine-ip>' if args.host == '0.0.0.0' else args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
