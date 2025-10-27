def sharpe(returns, eps=1e-9):
    import numpy as np
    r = np.asarray(returns)
    return float(r.mean() / (r.std()+eps) * (252**0.5))
