
import math

def top_levels(levels, n=3):
    bids = levels.get("bid", [])[:n]
    asks = levels.get("ask", [])[:n]
    return bids, asks

def multi_level_imbalance(levels, n=3):
    bids, asks = top_levels(levels, n)
    vb = sum(v for _, v in bids)
    va = sum(v for _, v in asks)
    denom = (vb + va) if (vb + va) != 0 else 1.0
    return (vb - va) / denom

def ofi(prev_levels, levels):
    # Order Flow Imbalance approx using best level changes
    if not prev_levels or not levels or not prev_levels["bid"] or not prev_levels["ask"]:
        return 0.0
    pb, vb = prev_levels["bid"][0]
    pa, va = prev_levels["ask"][0]
    cb, vb2 = levels["bid"][0]
    ca, va2 = levels["ask"][0]
    sign_b = 1.0 if cb > pb else (-1.0 if cb < pb else 0.0)
    sign_a = -1.0 if ca < pa else (1.0 if ca > pa else 0.0)
    return sign_b * vb2 - sign_a * va2

def depth_decay(levels, decay=0.7, n=5):
    bids, asks = top_levels(levels, n)
    w_b = sum((decay**i) * v for i, (_, v) in enumerate(bids))
    w_a = sum((decay**i) * v for i, (_, v) in enumerate(asks))
    return w_b, w_a

def rolling_vol(prices, window=50):
    if len(prices) < 2:
        return 0.0
    xs = prices[-window:]
    mu = sum(xs) / len(xs)
    var = sum((x - mu)**2 for x in xs) / max(1, len(xs)-1)
    return var**0.5
