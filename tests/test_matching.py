from src.sim.matching import OrderBook, BUY, SELL
from src.sim.pnl import realized_pnl

def test_price_time_priority_and_partial_fill():
    ob = OrderBook(tick_size=0.01)
    o1, _ = ob.place_limit(SELL, 100.00, 5.0)
    o2, _ = ob.place_limit(SELL, 100.00, 7.0)
    _, trades = ob.place_limit(BUY, 100.00, 8.0)
    assert len(trades) == 2
    assert trades[0].qty == 5.0 and trades[0].price == 100.00
    assert trades[1].qty == 3.0 and trades[1].price == 100.00
    snap = ob.depth_snapshot(levels=1)
    assert abs(snap['ask'][0][1] - 4.0) < 1e-9

def test_market_order_sweeps_and_pnl():
    ob = OrderBook(tick_size=0.01)
    ob.place_limit(SELL, 100.01, 10.0)
    ob.place_limit(BUY,  99.99,  10.0)
    _, trades = ob.place_market(BUY, 3.0)
    assert trades and trades[0].price == 100.01
    state = ob.as_state()
    mid = (99.99 + 100.01)/2.0
    pnl = realized_pnl(state['position'], state['cash'], mid)
    assert pnl < 0.0
