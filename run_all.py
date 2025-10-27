
import os, json, sys
from pathlib import Path

def main():
    # 0) Paths
    repo = Path(__file__).parent
    models_dir = repo / "models"
    report_dir = repo / "report"
    models_dir.mkdir(exist_ok=True, parents=True)
    report_dir.mkdir(exist_ok=True, parents=True)

    # 1) Train TCN predictor
    print("[1/4] Training Tiny TCN predictor...")
    from src.models.predictor_tcn import train_tcn
    model_path = train_tcn(out_path=str(models_dir / "model_tcn.pth"), steps=3000, window=32, epochs=2, lr=3e-3)
    print("Model saved to:", model_path)

    # 2) Backtest ALL scenarios with maker_seek strategy + microstructure cfg
    print("[2/4] Running multi-scenario backtest...")
    import yaml
    from src.sim.env import make_env
    from src.eval.backtest import run_backtest
    micro = {}
    micro_cfg = repo / "configs" / "microstructure.yaml"
    if micro_cfg.exists():
        with open(micro_cfg, "r") as f:
            micro = yaml.safe_load(f) or {}
    env = make_env({'scenario':'normal','seed':42,'microstructure': micro})
    strat_name = "maker_seek"
    with open(repo / "configs" / "strategy.yaml", "r") as f:
        strat_cfg = (yaml.safe_load(f) or {}).get("params", {})
    summary = run_backtest(env, steps=600, strategy=strat_name, strategy_cfg=strat_cfg, scenarios='all')
    print("Backtest summary:", json.dumps(summary, indent=2))

    # 3) Build aggregated PDF report
    print("[3/4] Building aggregated report PDF...")
    from src.eval.report import build_report
    build_report(str(report_dir))
    pdf_path = report_dir / "report.pdf"
    print("Report PDF:", pdf_path if pdf_path.exists() else "not found")

    # 4) Grid search leaderboard
    print("[4/4] Running small grid and generating leaderboard...")
    from src.tools.grid import run_grid
    lb = run_grid(out_dir=str(report_dir / "grid"))
    print("Leaderboard at:", lb)

    print("\\nArtifacts:")
    print("-", pdf_path)
    print("-", report_dir / "metrics_by_scenario.json")
    print("-", report_dir / "grid" / "leaderboard.csv")
    print("Done.")

if __name__ == "__main__":
    main()
