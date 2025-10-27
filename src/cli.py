import argparse, yaml
from pathlib import Path
from src.sim.env import make_env
from src.eval.backtest import run_backtest
import yaml
from src.models.predictor import train_predictor_main
from src.rl.train_ppo import train_rl_main
from src.eval.report import build_report

def _load_cfg(path):
    if not path: return {}
    with open(path,'r') as f: return yaml.safe_load(f)

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    sp = sub.add_parser('preprocess'); sp.add_argument('--config')
    st = sub.add_parser('train'); st.add_argument('--stage', choices=['gen','predictor','rl'], required=True); st.add_argument('--config')
    sb = sub.add_parser('backtest'); sb.add_argument('--scenarios', default='all'); sb.add_argument('--seed', type=int, default=42); sb.add_argument('--micro'); sb.add_argument('--strategy'); sb.add_argument('--strategy_cfg')
    sr = sub.add_parser('report'); sr.add_argument('--out', default='report/')

    args = ap.parse_args()
    if args.cmd == 'preprocess':
        print('[preprocess] placeholder')
    elif args.cmd == 'train':
        cfg = _load_cfg(args.config)
        if args.stage == 'predictor': train_predictor_main(cfg)
        elif args.stage == 'rl': train_rl_main(cfg)
        else: print('[gen] placeholder')
    elif args.cmd == 'backtest':
        micro = {}
        if args.micro:
            with open(args.micro,'r') as f: micro = yaml.safe_load(f)
        env = make_env({'scenario': 'normal', 'seed': args.seed, 'microstructure': micro})
        strat_name = None
        strat_cfg = None
        if args.strategy:
            strat_name = args.strategy
            if args.strategy_cfg:
                with open(args.strategy_cfg,'r') as f: strat_cfg = yaml.safe_load(f)
        scenarios = [s.strip() for s in args.scenarios.split(',')] if args.scenarios != 'all' else 'all'
        res = run_backtest(env, steps=500, strategy=strat_name, strategy_cfg=(strat_cfg or {}).get('params') if strat_cfg else None, scenarios=scenarios)
        print(res)
    elif args.cmd == 'report':
        build_report(args.out); print('report at', args.out)

if __name__ == '__main__':
    main()
