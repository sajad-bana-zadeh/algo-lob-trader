
from src.sim.matching import OrderBook, BUY, SELL, GTC
from src.sim.pnl import realized_pnl

def test_fees_and_impact_affect_pnl():
    ob = OrderBook()
    ob.taker_bps = 10.0  # 10 bps fee
    ob.slip_bps = 50.0   # 50 bps slippage
    ob.place_limit(SELL, 100.0, 10.0)  # external liquidity
    # Our market buy 1.0
    _, trades = ob.place_market(BUY, 1.0)
    st = ob.as_state()
    mid = 100.0  # best bid not set; assume mid ~ price for this rough check
    pnl = realized_pnl(st['position'], st['cash'], mid)
    # Expect negative P&L due to slippage+fees
    assert pnl < 0.0
