
import random
from .matching import OrderBook, BUY, SELL, GTC
from .pnl import realized_pnl
from .scenarios import ScenarioController

class LOBSimulator:
    def __init__(self, seed=42, scenario='normal', tick=0.01, microstructure=None):
        random.seed(seed)
        self.ob = OrderBook(tick_size=tick)
        microstructure = microstructure or {}
        self.ob.taker_bps = float(microstructure.get('taker_bps', 0.0))
        self.ob.maker_bps = float(microstructure.get('maker_bps', 0.0))
        self.ob.slip_bps = float(microstructure.get('slip_bps', 0.0))
        self.ob.impact_alpha = float(microstructure.get('impact_alpha', 0.0))
        self.ob.impact_beta = float(microstructure.get('impact_beta', 1.0))
        self.ob.impact_levels = int(microstructure.get('impact_levels', 3))
        self.scenario = scenario
        self.t = 0
        self._seed_book()
        self.sc = ScenarioController(self.ob, seed=seed)

    def _seed_book(self, center=100.0, depth=50.0, levels=5):
        for i in range(1, levels+1):
            # External liquidity (ours=False) to populate book
            self.ob.place_limit(SELL, center + i*self.ob.tick, depth/i, GTC, ours=False)
            self.ob.place_limit(BUY,  center - i*self.ob.tick, depth/i, GTC, ours=False)

    def reset(self, seed=None, scenario=None):
        if seed is not None: random.seed(seed)
        if scenario is not None: self.scenario = scenario
        self.__init__(seed or 42, scenario or self.scenario)
        return self._state()

    # Strategy-facing actions
    def limit(self, side: str, price: float, qty: float, tif: str=GTC, ours: bool=True):
        return self.ob.place_limit(side, price, qty, tif=tif, ours=ours)

    def market(self, side: str, qty: float, ours: bool=True):
        return self.ob.place_market(side, qty, ours=ours)

    def cancel(self, order_id: int) -> bool:
        return self.ob.cancel(order_id)

    def queue_position(self, order_id: int):
        return self.ob.get_queue_position(order_id)

    def step(self, action=None):
        self.t += 1
        # adversarial scenarios
        bb = self.ob._best_bid(); ba = self.ob._best_ask()
        if bb is not None and ba is not None:
            if self.scenario in ('spoof', 'multi_agent') and self.t % 200 == 1:
                self.sc.spoof(bb, ba, self.t, ttl=80, k_levels=2, size=40.0)
            if self.scenario in ('depth_collapse', 'multi_agent') and self.t % 300 == 50:
                self.sc.depth_collapse(factor=0.5, levels=3)
            if self.scenario in ('vol_spike', 'multi_agent') and self.t % 250 == 100:
                self.sc.vol_spike(slip_mult=1.5)
        self.sc.step(self.t)
        return type('StepResult',(),{'state': self._state(), 'reward': 0.0, 'done': False, 'info': {}})()

    def _state(self):
        bb = self.ob._best_bid(); ba = self.ob._best_ask()
        mid = None if bb is None or ba is None else (bb+ba)/2.0
        pnl = 0.0 if mid is None else realized_pnl(self.ob.position, self.ob.cash, mid)
        return {
            't': self.t,
            'mid': mid,
            'spread': None if bb is None or ba is None else (ba-bb),
            'levels': self.ob.depth_snapshot(),
            'position': self.ob.position,
            'cash': self.ob.cash,
            'pnl': pnl,
        }
