
import csv, os, importlib, shutil
from ..sim.env import make_env

def load_strategy(name, params):
    if not name:
        return None
    mod = importlib.import_module(f"src.strategy.{name}")
    cls = getattr(mod, "".join(p.title() for p in name.split("_")) + "Strategy")
    return cls(params)

def run_one(env, steps, log_dir, strategy, strategy_cfg):
    os.makedirs(log_dir, exist_ok=True)
    env.reset()
    strat = load_strategy(strategy, strategy_cfg or {}) if strategy else None
    equity, returns = [], []
    prev_pnl = None
    prev_n_trades = 0
    for t in range(steps):
        st = env.step().state
        if strat: strat.step(env, st)
        st = env.step().state
        pnl = st["pnl"]
        equity.append(pnl)
        if prev_pnl is not None: returns.append(pnl - prev_pnl)
        prev_pnl = pnl
        # log new trades
        ob = env.ob
        new_trades = ob.trades[prev_n_trades:]
        if new_trades:
            tpath = os.path.join(log_dir, 'trades.csv')
            write_header = not os.path.exists(tpath)
            with open(tpath, 'a', newline='') as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(['ts','price','eff_price','qty','buy_id','sell_id','taker_bps','maker_bps','taker_is_ours','maker_is_ours','taker_fee','maker_fee'])
                for tr in new_trades:
                    w.writerow([tr.ts, tr.price, getattr(tr,'eff_price',tr.price), tr.qty, tr.buy_id, tr.sell_id, ob.taker_bps, ob.maker_bps, getattr(tr,'taker_is_ours',False), getattr(tr,'maker_is_ours',False), getattr(tr,'taker_fee',0.0), getattr(tr,'maker_fee',0.0)])
            prev_n_trades += len(new_trades)
    # write equity/returns
    with open(os.path.join(log_dir, "equity.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t","equity"]); [w.writerow([i, eq]) for i, eq in enumerate(equity)]
    with open(os.path.join(log_dir, "returns.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t","ret"]); [w.writerow([i+1, r]) for i, r in enumerate(returns)]
    return {"final_pnl": equity[-1] if equity else 0.0}

def run_backtest(env, steps=500, log_dir="report", strategy=None, strategy_cfg=None, scenarios=None):
    """
    If scenarios is a list (e.g., ['normal','spoof','depth_collapse','vol_spike','multi_agent']),
    run each scenario into its own subdir and return a summary dict.
    """
    if not scenarios or scenarios == "all":
        scenarios = ['normal','spoof','depth_collapse','vol_spike','multi_agent']
    summary = {}
    for sc in scenarios:
        # rebuild env per scenario
        env = make_env({'scenario': sc, 'seed': 42, 'microstructure': getattr(env, 'microstructure', {}) if hasattr(env,'microstructure') else {}})
        subdir = os.path.join(log_dir, sc)
        res = run_one(env, steps, subdir, strategy, strategy_cfg)
        summary[sc] = res
    # also write summary file
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "summary.json"), "w") as f:
        import json; json.dump(summary, f, indent=2)
    return summary
