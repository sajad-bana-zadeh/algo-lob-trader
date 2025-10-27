
import torch, torch.nn as nn, numpy as np, os, json
from typing import Tuple
from src.features.store import multi_level_imbalance, ofi, depth_decay

def _feat_from_state(state) -> np.ndarray:
    lv = state.get("levels", {"bid": [], "ask": []})
    imb = multi_level_imbalance(lv, n=3)
    # simple proxies; OFI needs prev levels, but for batch gen we approximate with 0
    wb, wa = depth_decay(lv, decay=0.7, n=5)
    spread = state.get("spread") or 1e-6
    mid = state.get("mid") or 100.0
    return np.array([imb, (wb - wa), spread, mid], dtype=np.float32)

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, k, d=1):
        super().__init__()
        self.pad = (k-1)*d
        self.conv = nn.Conv1d(in_ch, out_ch, k, dilation=d)
    def forward(self, x):
        x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)

class TinyTCN(nn.Module):
    def __init__(self, in_dim=4, hidden=32, k=3, layers=2):
        super().__init__()
        ch = hidden
        self.inp = nn.Linear(in_dim, ch)
        self.tcn = nn.ModuleList([CausalConv1d(ch, ch, k, d=2**i) for i in range(layers)])
        self.head = nn.Linear(ch, 1)
        self.drop = nn.Dropout(0.2)
    def forward(self, x):  # x: (B, T, F)
        h = torch.tanh(self.inp(x))          # (B,T,ch)
        h = h.transpose(1,2)                 # (B,ch,T)
        for conv in self.tcn:
            h = torch.tanh(conv(h))
            h = self.drop(h)
        h = h.transpose(1,2)                 # (B,T,ch)
        y = self.head(h)                     # (B,T,1)
        return y.squeeze(-1)                 # (B,T)

def generate_dataset(steps=5000, window=32):
    from src.sim.env import make_env
    env = make_env({'scenario':'normal','seed':123})
    st = env.reset()
    X, y = [], []
    buf = []
    mids = []
    for t in range(steps+window+1):
        # random small interaction to move book
        if t % 2 == 0: env.market("BUY", 1.0, ours=False)
        else: env.market("SELL", 1.0, ours=False)
        st = env.step().state
        buf.append(_feat_from_state(st))
        mids.append(st["mid"] or 100.0)
        if len(buf) >= window+1:
            # features: window frames -> predict next mid return
            x = np.stack(buf[-(window+1):-1], axis=0)
            ret = np.log((mids[-1] + 1e-9)/(mids[-2] + 1e-9))
            X.append(x); y.append(ret)
    X = np.stack(X, axis=0)  # (N, T, F)
    y = np.array(y, dtype=np.float32)
    return X, y

def train_tcn(out_path='models/model_tcn.pth', steps=5000, window=32, epochs=2, lr=3e-3):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    X, y = generate_dataset(steps=steps, window=window)
    X = torch.from_numpy(X).float()
    y = torch.from_numpy(y).float()
    net = TinyTCN(in_dim=X.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        pred = net(X)[:, -1]  # use last time step prediction
        loss = loss_fn(pred, y)
        loss.backward(); opt.step()
    torch.save({'state_dict': net.state_dict(), 'in_dim': X.shape[-1], 'window': window}, out_path)
    return out_path

def load_tcn(path='models/model_tcn.pth') -> TinyTCN:
    ckpt = torch.load(path, map_location='cpu')
    net = TinyTCN(in_dim=ckpt.get('in_dim', 4))
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    return net

def predict_with_tcn(net: TinyTCN, seq) -> float:
    # seq: list/array of feature vectors (T,F)
    import numpy as np, torch
    x = torch.as_tensor(np.asarray(seq), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        y = net(x)[:, -1]
    return float(y.item())
