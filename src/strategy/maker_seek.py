
import random
from typing import Optional

BUY = "BUY"
SELL = "SELL"
GTC = "GTC"
IOC = "IOC"
FOK = "FOK"

from src.signals.simple import simple_signal

from src.signals.simple import simple_signal

from src.signals.simple import simple_signal
from src.models.predictor_unc import SimpleDropoutPredictor
from src.models.predictor_tcn import load_tcn, predict_with_tcn

class MakerSeekStrategy:
    """
    Very simple maker-seeking strategy:
    - Tries to keep a resting bid and ask (GTC) one tick inside the current best.
    - Cancels and replaces if queue position is too deep.
    - Occasionally uses IOC to take small size when spread is wide.
    This is purely for exercising the engine; not profitable by design.
    """
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.bid_id: Optional[int] = None
        self.ask_id: Optional[int] = None
        self.tick = self.cfg.get("tick", 0.01)
        self.rest_size = float(self.cfg.get("rest_size", 1.0))
        self.max_size = float(self.cfg.get("max_size", 3.0))
        self.qpos_max = int(self.cfg.get("qpos_max", 10))
        self.take_prob = float(self.cfg.get("take_prob", 0.05))
        self.ioc_size = float(self.cfg.get("ioc_size", 0.5))
        self.fok_size = float(self.cfg.get("fok_size", 1.0))
        self.use_fok = bool(self.cfg.get("use_fok", True))
        self.use_predictor = bool(self.cfg.get("use_predictor", True))
        self.pred = SimpleDropoutPredictor() if self.use_predictor else None
        # try load TCN
        try:
            self.tcn = load_tcn()
        except Exception:
            self.tcn = None
        self.window = int(self.cfg.get('window', 32))
        self._feat_buf = []

    def _place_resting(self, env, state):
        levels = state["levels"]
        # derive reference prices
        best_bid = levels["bid"][0][0] if levels["bid"] else None
        best_ask = levels["ask"][0][0] if levels["ask"] else None
        if best_bid is None or best_ask is None:
            return
        # place/refresh bid
        if self.bid_id is None:
            price = best_bid + self.tick  # improve by 1 tick
            size = self._size_from_signal_vol(state, self.rest_size)
            oid, _ = env.limit(BUY, price, size, GTC, ours=True)
            self.bid_id = oid
        # place/refresh ask
        if self.ask_id is None:
            price = best_ask - self.tick
            size = self._size_from_signal_vol(state, self.rest_size)
            oid, _ = env.limit(SELL, price, size, GTC, ours=True)
            self.ask_id = oid

    def _maintain_queue(self, env):
        # cancel if queue position too deep
        if self.bid_id is not None:
            qpos = env.queue_position(self.bid_id)
            if qpos is None or qpos > self.qpos_max:
                env.cancel(self.bid_id)
                self.bid_id = None
        if self.ask_id is not None:
            qpos = env.queue_position(self.ask_id)
            if qpos is None or qpos > self.qpos_max:
                env.cancel(self.ask_id)
                self.ask_id = None

    
    def _size_from_signal_vol(self, state, base):
        # simple volatility proxy: spread/mid (bounded)
        mid = state.get("mid") or 1.0
        spread = state.get("spread") or (1.0 * self.tick)
        vol_proxy = min(0.01, max(0.00001, spread / max(1e-9, mid)))
        sig = simple_signal(state)
        if self.pred is not None:
            mu, std = self.pred.predict_one(state)
        else:
            mu, std = 0.0, 0.0
        # optional TCN contribution
        from src.models.predictor_tcn import _feat_from_state
        self._feat_buf.append(_feat_from_state(state))
        if len(self._feat_buf) > self.window:
            self._feat_buf = self._feat_buf[-self.window:]
        tcn_mu = 0.0
        if self.tcn is not None and len(self._feat_buf) >= self.window:
            try: tcn_mu = predict_with_tcn(self.tcn, self._feat_buf)
            except Exception: tcn_mu = 0.0
        # combine
        sig += 0.5*mu + 0.5*tcn_mu
        # damp by uncertainty
        damp = max(0.3, 1.0 - 3.0*std)
        # size grows with |sig| and shrinks with vol; and shrinks with uncertainty (damp)
        mag = min(1.0, abs(sig) / 2.0)
        scale = (1.0 + 2.0 * mag) * (0.5 + 0.5 * (0.005 / (vol_proxy + 1e-9)))
        return float(max(self.tick, min(self.max_size, base * scale * damp)))
def _opportunistic_takes(self, env, state):
        # If spread wide and random chance, send IOC/FOK small take
        levels = state["levels"]
        if not levels["bid"] or not levels["ask"]:
            return
        best_bid, best_ask = levels["bid"][0][0], levels["ask"][0][0]
        spread = best_ask - best_bid
        sig = simple_signal(state)
        take_bias = 0.5 + 0.25*sig  # tilt BUY if sig>0
        if spread >= 2*self.tick and random.random() < self.take_prob:
            side = BUY if random.random() < take_bias else SELL
            if self.use_fok:
                price = best_ask if side == BUY else best_bid
                size = self._size_from_signal_vol(state, self.fok_size)
                env.limit(side, price, size, FOK, ours=True)
            else:
                size = self._size_from_signal_vol(state, self.ioc_size)
                env.market(side, size, ours=True)

    def step(self, env, state):
        self._maintain_queue(env)
        self._place_resting(env, state)
        self._opportunistic_takes(env, state)
        # no direct reward; P&L realized via env
        return {}
