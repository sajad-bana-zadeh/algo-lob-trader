
from src.sim.matching import OrderBook, BUY, SELL, IOC, FOK, GTC

def test_ioc_does_not_rest():
    ob = OrderBook()
    # set up one ask @ 100 with qty=1
    ob.place_limit(SELL, 100.0, 1.0)
    # place IOC buy for qty larger than available; remainder should not rest
    _, trades = ob.place_limit(BUY, 100.0, 3.0, tif=IOC)
    # consumed 1.0, remainder 2.0 should be dropped
    assert sum(q for _,q in ob.depth_snapshot()['bid']) == 0.0

def test_fok_requires_full_fill():
    ob = OrderBook()
    ob.place_limit(SELL, 100.0, 1.0)  # only 1 available
    # FOK buy for 2.0 should execute nothing
    _, trades = ob.place_limit(BUY, 100.0, 2.0, tif=FOK)
    assert trades == []
