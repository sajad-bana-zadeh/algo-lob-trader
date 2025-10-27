from .simulator import LOBSimulator
def make_env(cfg=None, seed=42):
    cfg = cfg or {}
    micro = cfg.get('microstructure') or {}
    return LOBSimulator(seed=cfg.get('seed',seed), scenario=cfg.get('scenario','normal'), microstructure=micro)
