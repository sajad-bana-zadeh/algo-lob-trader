
def microprice(levels):
    if not levels["bid"] or not levels["ask"]:
        return None
    p_b, v_b = levels["bid"][0]
    p_a, v_a = levels["ask"][0]
    denom = (v_b + v_a) if (v_b + v_a) != 0 else 1.0
    return (p_a * v_b + p_b * v_a) / denom

def imbalance(levels):
    if not levels["bid"] or not levels["ask"]:
        return 0.0
    v_b = levels["bid"][0][1]
    v_a = levels["ask"][0][1]
    denom = (v_b + v_a) if (v_b + v_a) != 0 else 1.0
    return (v_b - v_a) / denom

def simple_signal(state):
    # Score: microprice distance from mid + imbalance
    mid = state.get("mid")
    levels = state.get("levels", {"bid": [], "ask": []})
    mp = microprice(levels)
    imb = imbalance(levels)
    if mid is None or mp is None:
        return 0.0
    # scaled score in ticks
    spread = state.get("spread") or 1e-9
    score = ((mp - mid) / max(spread, 1e-9)) + 0.5 * imb
    return float(max(-3.0, min(3.0, score)))
