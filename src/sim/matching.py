
from dataclasses import dataclass, field
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple
import itertools, time, math

BUY = "BUY"
SELL = "SELL"

GTC = "GTC"
IOC = "IOC"
FOK = "FOK"

@dataclass
class Order:
    order_id: int
    side: str                    # BUY or SELL
    qty: float                   # remaining quantity
    price: Optional[float] = None  # None => market order
    ts: float = field(default_factory=lambda: time.time())
    maker: bool = False
    tif: str = GTC               # GTC/IOC/FOK
    ours: bool = True            # whether this order belongs to our strategy

@dataclass
class Trade:
    price: float                 # maker book price
    qty: float
    eff_price: float             # taker effective price (slippage/impact applied)
    buy_id: int
    sell_id: int
    ts: float
    taker_is_ours: bool = False
    maker_is_ours: bool = False
    taker_fee: float = 0.0
    maker_fee: float = 0.0

class OrderBook:
    """
    Price–time priority limit order book with market/limit/IOC/FOK and cancels.
    Includes simple taker slippage and temporary market impact for effective execution price.
    Supports maker/taker fees in bps and optional maker rebate (negative maker_bps).
    """
    def __init__(self, tick_size: float = 0.01):
        self.tick = tick_size
        self.bids: Dict[float, Deque[Order]] = {}
        self.asks: Dict[float, Deque[Order]] = {}
        self.order_index: Dict[int, Tuple[str, float]] = {}
        self._id_counter = itertools.count(1)
        self.trades: List[Trade] = []
        # P&L state for OUR strategy
        self.position = 0.0
        self.cash = 0.0
        # fees (bps of notional). maker_bps may be negative to model rebates.
        self.taker_bps = 0.0
        self.maker_bps = 0.0
        # execution microstructure params
        self.slip_bps = 0.0          # taker slippage (bps over maker price)
        self.impact_alpha = 0.0      # temporary impact alpha
        self.impact_beta = 1.0       # temporary impact beta
        self.impact_levels = 3       # effective depth over first k levels

    # ---------- Helpers ----------
    def _best_bid(self) -> Optional[float]:
        return max(self.bids.keys()) if self.bids else None

    def _best_ask(self) -> Optional[float]:
        return min(self.asks.keys()) if self.asks else None

    def mid(self) -> Optional[float]:
        bb, ba = self._best_bid(), self._best_ask()
        return None if bb is None or ba is None else (bb + ba) / 2.0

    def spread(self) -> Optional[float]:
        bb, ba = self._best_bid(), self._best_ask()
        return None if bb is None or ba is None else max(0.0, ba - bb)

    def _round(self, price: float) -> float:
        k = round(price / self.tick)
        return float(k * self.tick)

    def _depth_at_best_side(self, side_opposite: str, levels: int) -> float:
        """Aggregate available quantity over first k price levels on the opposite side."""
        if side_opposite == BUY:
            items = sorted(self.bids.items(), key=lambda kv: kv[0], reverse=True)
        else:
            items = sorted(self.asks.items(), key=lambda kv: kv[0])
        total = 0.0
        for _, dq in items[:levels]:
            total += sum(o.qty for o in dq)
        return total

    # ---------- Public API ----------
    def next_order_id(self) -> int:
        return next(self._id_counter)

    def place_limit(self, side: str, price: float, qty: float, tif: str = GTC, ours: bool = True):
        """Place a limit order. For FOK: require full fill availability; for IOC: do not rest residuals."""
        oid = self.next_order_id()
        order = Order(order_id=oid, side=side, qty=float(qty), price=self._round(price), tif=tif, ours=ours)
        trades: List[Trade] = []
        # FOK pre-check: estimate total available at or better price
        if tif == FOK:
            avail = self._available_to_fill(side, order.price)
            if avail + 1e-12 < order.qty:  # cannot fully fill
                return oid, trades  # canceled without execution

        trades = self._match(order)  # consumes against opposite book if crossing
        if order.qty > 1e-12 and tif == GTC:
            order.maker = True
            book = self.bids if side == BUY else self.asks
            dq = book.setdefault(order.price, deque())
            dq.append(order)  # FIFO
            self.order_index[oid] = (side, order.price)
        # IOC residual is dropped (not resting)
        return oid, trades

    def place_market(self, side: str, qty: float, ours: bool = True):
        oid = self.next_order_id()
        order = Order(order_id=oid, side=side, qty=float(qty), price=None, tif=IOC, ours=ours)
        trades = self._match(order)
        return oid, trades

    def place_limit_external_liquidity(self, side: str, price: float, qty: float):
        """Convenience: add resting liquidity that is NOT ours (ours=False)."""
        return self.place_limit(side, price, qty, tif=GTC, ours=False)

    def cancel(self, order_id: int) -> bool:
        meta = self.order_index.pop(order_id, None)
        if meta is None:
            return False
        side, price = meta
        book = self.bids if side == BUY else self.asks
        dq = book.get(price)
        if not dq:
            return False
        for i, o in enumerate(dq):
            if o.order_id == order_id:
                del dq[i]
                if not dq:
                    book.pop(price, None)
                return True
        return False

    def get_queue_position(self, order_id: int) -> Optional[int]:
        """Return 0-based index within its price level, or None if not resting."""
        meta = self.order_index.get(order_id)
        if not meta:
            return None
        side, price = meta
        dq = (self.bids if side == BUY else self.asks).get(price)
        if not dq:
            return None
        for i, o in enumerate(dq):
            if o.order_id == order_id:
                return i
        return None

    # ---------- Matching core ----------
    def _available_to_fill(self, side: str, limit_price: float) -> float:
        """Return available opposite quantity at prices that would cross with this limit."""
        total = 0.0
        if side == BUY:
            # asks at or below limit_price
            for p in sorted(self.asks.keys()):
                if p <= limit_price + 1e-12:
                    total += sum(o.qty for o in self.asks[p])
                else:
                    break
        else:
            # bids at or above limit_price
            for p in sorted(self.bids.keys(), reverse=True):
                if p >= limit_price - 1e-12:
                    total += sum(o.qty for o in self.bids[p])
                else:
                    break
        return total

    def _match(self, taker: Order) -> List[Trade]:
        trades: List[Trade] = []
        opp_book = self.asks if taker.side == BUY else self.bids

        def cross_possible() -> bool:
            best = self._best_ask() if taker.side == BUY else self._best_bid()
            if best is None:
                return False
            if taker.price is None:  # market
                return True
            return (taker.side == BUY and taker.price >= best) or (taker.side == SELL and taker.price <= best)

        while taker.qty > 1e-12 and cross_possible():
            lvl_price = self._best_ask() if taker.side == BUY else self._best_bid()
            if lvl_price is None:
                break
            dq = opp_book[lvl_price]
            maker = dq[0]
            trade_qty = min(taker.qty, maker.qty)

            # Effective execution price for the taker (slippage + impact)
            sign = +1.0 if taker.side == BUY else -1.0
            slip = self.slip_bps * 1e-4 * lvl_price
            Deff = max(1e-9, self._depth_at_best_side(SELL if taker.side == BUY else BUY, self.impact_levels))
            impact = self.impact_alpha * (trade_qty / Deff) ** self.impact_beta * lvl_price
            eff_price = lvl_price + sign * (slip + impact)

            # fees computed on maker price notional
            _notional = lvl_price * trade_qty
            _taker_fee = self.taker_bps * 1e-4 * _notional
            _maker_fee = self.maker_bps * 1e-4 * _notional
            t = Trade(price=lvl_price, qty=trade_qty, eff_price=eff_price,
                      buy_id=taker.order_id if taker.side == BUY else maker.order_id,
                      sell_id=taker.order_id if taker.side == SELL else maker.order_id,
                      ts=time.time(),
                      taker_is_ours=bool(taker.ours), maker_is_ours=bool(maker.ours),
                      taker_fee=_taker_fee, maker_fee=_maker_fee)
            trades.append(t)

            # Accounting: taker (if ours) and maker (if ours)
            self._apply_trade_pnl(t, taker=taker, maker=maker)

            # consume
            taker.qty -= trade_qty
            maker.qty -= trade_qty
            if maker.qty <= 1e-12:
                dq.popleft()
                self.order_index.pop(maker.order_id, None)
                if not dq:
                    opp_book.pop(lvl_price, None)

        self.trades.extend(trades)
        return trades

    # ---------- P&L / Cashflow accounting ----------
    def _apply_trade_pnl(self, trade: Trade, taker: Order, maker: Order):
        """Update OUR inventory and cash if either side belongs to us."""
        notional_eff = trade.eff_price * trade.qty  # what taker effectively pays/receives
        # Taker side (ours)
        if taker.ours:
            if taker.side == BUY:
                self.position += trade.qty
                self.cash -= notional_eff
            else:
                self.position -= trade.qty
                self.cash += notional_eff
            # taker fee
            self.cash -= trade.taker_fee
        # Maker side (ours)
        if maker.ours:
            # As maker, we transact at maker price (trade.price), collect/pay maker fee
            maker_notional = trade.price * trade.qty
            if maker.side == SELL:
                # our resting ask sold => we receive cash and decrease position
                self.position -= trade.qty
                self.cash += maker_notional
            else:
                # our resting bid bought => we pay cash and increase position
                self.position += trade.qty
                self.cash -= maker_notional
            # maker fee (rebate if negative)
            self.cash -= trade.maker_fee

    # ---------- Introspection ----------
    def depth_snapshot(self, levels: int = 5) -> Dict[str, List[Tuple[float, float]]]:
        bids = sorted(self.bids.items(), key=lambda kv: kv[0], reverse=True)[:levels]
        asks = sorted(self.asks.items(), key=lambda kv: kv[0])[:levels]
        def agg(arr):
            return [(p, sum(o.qty for o in dq)) for p, dq in arr]
        return {"bid": agg(bids), "ask": agg(asks)}

    def as_state(self, levels: int = 5) -> dict:
        bb, ba = self._best_bid(), self._best_ask()
        return {
            "mid": None if bb is None or ba is None else (bb + ba)/2.0,
            "spread": None if bb is None or ba is None else (ba - bb),
            "levels": self.depth_snapshot(levels),
            "position": self.position,
            "cash": self.cash,
        }
