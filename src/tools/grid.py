
import os, itertools, json, csv
from ..sim.env import make_env
from ..eval.backtest import run_backtest

def run_grid(out_dir="report/grid", scenarios=("normal","spoof","depth_collapse","vol_spike"), slips=(1.0,2.0), takes=(0.02,0.05)):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    idx = 0
    for sc, slip, take in itertools.product(scenarios, slips, takes):
        idx += 1
        micro = {"taker_bps": 1.0, "maker_bps": -0.2, "slip_bps": slip*2.0, "impact_alpha": 0.02, "impact_beta": 1.0, "impact_levels": 3}
        env = make_env({'scenario':'normal','seed':42,'microstructure': micro})
        strat_cfg = {"rest_size": 1.0, "qpos_max": 8, "take_prob": take, "ioc_size": 0.5, "fok_size": 1.0, "use_fok": True, "use_predictor": True}
        res = run_backtest(env, steps=400, strategy="maker_seek", strategy_cfg=strat_cfg, scenarios=[sc])
        # read metrics
        mpath = os.path.join("report", sc, "returns.csv")
        # better: use report aggregator
        from ..eval.report import _read_series, _metrics_from_returns
        _, rets = _read_series(os.path.join("report", sc, "returns.csv"))
        metrics = _metrics_from_returns(rets)
        rows.append({"scenario": sc, "slip_mult": slip, "take_prob": take, "sharpe": metrics["sharpe"], "sortino": metrics["sortino"], "hit_rate": metrics["hit_rate"], "mean": metrics["avg"], "std": metrics["std"]})
    # write leaderboard
    path = os.path.join(out_dir, "leaderboard.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return path
