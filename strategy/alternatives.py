"""Alternative strategy types for testing. All are long-only, spot, 1% risk per trade.

Every strategy can use a BTC market filter (regime=True): only open new trades while BTC
itself is above its own 200-bar EMA. The BTC feed must then be added as the second data feed.

  MeanReversion  "buy the dip": RSI very low (optionally only in an uptrend), sell on the bounce
  Breakout       "buy the breakout": price beats its highest high of N bars, sell on an M-bar low
  BollingerDip   price closes below the lower Bollinger band, sell back at the middle band
  EmaCross       the current bot's rules (EMA crossover + RSI < 70), for comparison
"""
import backtrader as bt

import config
from risk.position import position_size


class Base(bt.Strategy):
    params = dict(
        risk_pct=config.RISK_PER_TRADE,
        max_pos_pct=config.MAX_POSITION_PCT,
        stop_mult=2.0,          # initial stop = stop_mult * ATR below entry
        target_mult=0.0,        # >0: fixed take-profit at target_mult * ATR
        trail=False,            # True: the stop trails the price
        regime=False,           # True: only buy while BTC > its EMA(regime_period)
        regime_period=200,
        indicator_exit=True,    # False: exit only by stop / target / time limit
        max_bars=0,             # >0: sell after this many bars in the trade
        trade_from=None,        # datetime: no new trades before this (earlier bars only warm up indicators)
        min_target_pct=0.0,     # skip if the take-profit is closer than this (fraction of price)
        max_stop_pct=1.0,       # skip if the stop-loss is farther than this
        verbose=False,          # print every closed trade
    )

    def notify_trade(self, trade):
        if self.p.verbose and trade.isclosed:
            opened = bt.num2date(trade.dtopen)
            closed = bt.num2date(trade.dtclose)
            hours = (closed - opened).total_seconds() / 3600
            print(f"  {opened:%Y-%m-%d %H:%M}  ->  {closed:%Y-%m-%d %H:%M}  {hours:>5.0f}h  "
                  f"entry {trade.price:<12.6g} P&L {trade.pnlcomm:>+8.2f} USDT  {'WIN' if trade.pnlcomm > 0 else 'loss'}")

    def __init__(self):
        self.atr = bt.ind.ATR(self.data0, period=14)
        if self.p.regime:
            self.btc_ema = bt.ind.EMA(self.data1.close, period=self.p.regime_period)
        self.orders = []
        self.setup()

    # subclasses implement these
    def setup(self): ...
    def entry_signal(self) -> bool: ...
    def exit_signal(self) -> bool: return False

    def regime_ok(self) -> bool:
        return not self.p.regime or self.data1.close[0] > self.btc_ema[0]

    def notify_order(self, order):
        if not order.alive() and order in self.orders:
            self.orders.remove(order)

    def next(self):
        if self.orders and not self.position:
            return
        if not self.position:
            if self.p.trade_from and self.data0.datetime.datetime(0) < self.p.trade_from:
                return
            if self.regime_ok() and self.entry_signal():
                self.enter()
        elif (self.p.indicator_exit and self.exit_signal()) or \
                (self.p.max_bars and len(self) - self.entry_bar >= self.p.max_bars):
            for o in list(self.orders):
                self.cancel(o)
            self.close()

    def enter(self):
        entry = self.data0.close[0]
        dist = self.p.stop_mult * self.atr[0]
        if dist / entry > self.p.max_stop_pct:
            return
        if self.p.target_mult and self.p.target_mult * self.atr[0] / entry < self.p.min_target_pct:
            return
        size = position_size(self.broker.getvalue(), self.broker.getcash(),
                             entry, entry - dist, self.p.risk_pct, self.p.max_pos_pct)
        if size <= 0:
            return
        kw = dict(size=size, exectype=bt.Order.Market, stopprice=entry - dist)
        if self.p.trail:
            kw.update(stopexec=bt.Order.StopTrail, stopargs=dict(trailamount=dist))
        if self.p.target_mult:
            kw.update(limitprice=entry + self.p.target_mult * self.atr[0])
        else:
            kw.update(limitexec=None)
        self.orders = [o for o in self.buy_bracket(**kw) if o is not None]
        self.entry_bar = len(self)


class MeanReversion(Base):
    params = dict(rsi_period=2, rsi_entry=10, rsi_exit=60, trend_period=200, stop_mult=2.5)

    def setup(self):
        self.rsi = bt.ind.RSI(self.data0.close, period=self.p.rsi_period, safediv=True)
        self.trend = bt.ind.EMA(self.data0.close, period=self.p.trend_period) if self.p.trend_period else None

    def entry_signal(self):
        uptrend = self.trend is None or self.data0.close[0] > self.trend[0]
        return uptrend and self.rsi[0] < self.p.rsi_entry

    def exit_signal(self):
        return self.rsi[0] > self.p.rsi_exit


class Breakout(Base):
    params = dict(entry_period=20, exit_period=10, stop_mult=2.0)

    def setup(self):
        # use the previous bars only, so the current bar can't "see itself"
        self.hh = bt.ind.Highest(self.data0.high(-1), period=self.p.entry_period)
        self.ll = bt.ind.Lowest(self.data0.low(-1), period=self.p.exit_period)

    def entry_signal(self):
        return self.data0.close[0] > self.hh[0]

    def exit_signal(self):
        return self.data0.close[0] < self.ll[0]


class BollingerDip(Base):
    params = dict(bb_period=20, devfactor=2.0, trend_period=200, stop_mult=2.5)

    def setup(self):
        self.bb = bt.ind.BollingerBands(self.data0.close, period=self.p.bb_period, devfactor=self.p.devfactor)
        self.trend = bt.ind.EMA(self.data0.close, period=self.p.trend_period) if self.p.trend_period else None

    def entry_signal(self):
        uptrend = self.trend is None or self.data0.close[0] > self.trend[0]
        return uptrend and self.data0.close[0] < self.bb.bot[0]

    def exit_signal(self):
        return self.data0.close[0] > self.bb.mid[0]


class EmaCross(Base):
    params = dict(fast=20, slow=50, rsi_max=70)

    def setup(self):
        self.cross = bt.ind.CrossOver(bt.ind.EMA(self.data0.close, period=self.p.fast),
                                      bt.ind.EMA(self.data0.close, period=self.p.slow))
        self.rsi = bt.ind.RSI(self.data0.close, period=14)

    def entry_signal(self):
        return self.cross[0] > 0 and self.rsi[0] < self.p.rsi_max

    def exit_signal(self):
        return self.cross[0] < 0


STRATEGIES = {"MeanReversion": MeanReversion, "Breakout": Breakout,
              "BollingerDip": BollingerDip, "EmaCross": EmaCross}
