
import numpy as np

class SimpleDropoutPredictor:
    """
    Lightweight uncertainty-aware predictor:
    - Input: state dict with levels/mid/spread
    - Uses hand-crafted features (imbalance, OFI, depth decay) + dropout noise to emulate uncertainty.
    - Returns: mean score and std as uncertainty.
    """
    def __init__(self, p_drop=0.2, n_samples=20):
        self.p = float(p_drop)
        self.n = int(n_samples)
        from src.features.store import multi_level_imbalance, ofi, depth_decay
        self._imb = multi_level_imbalance
        self._ofi = ofi
        self._dd = depth_decay
        self._prev_levels = None

    def _features(self, state):
        levels = state.get("levels", {"bid": [], "ask": []})
        imb = self._imb(levels, n=3)
        ofi_val = self._ofi(self._prev_levels, levels)
        w_b, w_a = self._dd(levels, decay=0.7, n=5)
        spread = state.get("spread") or 1e-6
        mid = state.get("mid") or 100.0
        self._prev_levels = levels
        return np.array([imb, ofi_val, (w_b - w_a), spread, mid], dtype=float)

    def predict_one(self, state):
        x = self._features(state)
        # linear score with noise ~ dropout proxy
        w = np.array([1.2, 0.8, 0.003, -0.5, 0.0])
        samples = []
        for _ in range(self.n):
            mask = (np.random.rand(*x.shape) > self.p).astype(float)
            s = (w * x * mask).sum()
            samples.append(np.tanh(s))  # squash
        arr = np.array(samples, dtype=float)
        return float(arr.mean()), float(arr.std() + 1e-9)
