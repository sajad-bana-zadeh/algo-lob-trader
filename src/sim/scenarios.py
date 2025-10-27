
import time, random
from .matching import BUY, SELL, GTC

class ScenarioController:
    def __init__(self, ob, seed=42):
        random.seed(seed)
        self.ob = ob
        self.active_spoofs = []  # list of (order_id, expire_step)

    def spoof(self, center_bid, center_ask, now_step, ttl=50, k_levels=2, size=30.0):
        # inject spoof orders near best with ours=False, cancel after TTL
        # place large bid and ask on both sides to mislead depth
        for i in range(1, k_levels+1):
            oid_b, _ = self.ob.place_limit(BUY, center_bid + i*self.ob.tick, size, GTC, ours=False)
            oid_a, _ = self.ob.place_limit(SELL, center_ask - i*self.ob.tick, size, GTC, ours=False)
            self.active_spoofs.append((oid_b, now_step + ttl))
            self.active_spoofs.append((oid_a, now_step + ttl))

    def depth_collapse(self, factor=0.5, levels=3):
        # reduce quantities on top levels
        for side_book in (self.ob.bids, self.ob.asks):
            for i, (p, dq) in enumerate(sorted(side_book.items(), key=lambda kv: kv[0], reverse=(side_book is self.ob.bids))):
                if i >= levels: break
                for o in dq:
                    o.qty *= factor

    def vol_spike(self, slip_mult=2.0):
        # temporarily increase slippage to emulate high vol
        self.ob.slip_bps *= slip_mult

    def step(self, now_step):
        # cancel expired spoof orders
        keep = []
        for oid, exp in self.active_spoofs:
            if now_step >= exp:
                self.ob.cancel(oid)
            else:
                keep.append((oid, exp))
        self.active_spoofs = keep
