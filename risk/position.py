"""Position sizing: risk a fixed fraction of equity per trade."""


def position_size(equity: float, cash: float, entry: float, stop: float,
                  risk_pct: float, max_position_pct: float) -> float:
    """Return how many coins to buy so that hitting the stop loses `risk_pct` of equity.

    Example: equity 10,000, risk 1% -> may lose 100 USDT.
    Entry 60,000, stop 59,000 -> 1,000 risk per coin -> size 0.1 BTC (6,000 USDT).
    The size is capped so the order never needs more than `max_position_pct` of cash.
    """
    risk_per_unit = entry - stop
    if risk_per_unit <= 0 or entry <= 0:
        return 0.0
    size = (equity * risk_pct) / risk_per_unit
    max_affordable = (cash * max_position_pct) / entry
    return max(0.0, min(size, max_affordable))
