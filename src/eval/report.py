
import os, json
import matplotlib.pyplot as plt
from .trade_summary import summarize_trades
from matplotlib.backends.backend_pdf import PdfPages
import csv, math

def _read_series(path):
    xs, ys = [], []
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            xs.append(int(row["t"]))
            key = [k for k in row.keys() if k != "t"][0]
            ys.append(float(row[key]))
    return xs, ys

def _metrics_from_returns(returns):
    import numpy as np
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        return {"sharpe": 0.0, "sortino": 0.0, "hit_rate": 0.0, "avg": 0.0, "std": 0.0}
    avg = r.mean(); std = r.std() + 1e-12
    downside = r[r < 0.0]
    dd = downside.std() + 1e-12 if downside.size > 0 else 1e-12
    ann = math.sqrt(252)
    sharpe = float(avg / std * ann); sortino = float(avg / dd * ann)
    hit = float((r > 0).mean())
    return {"sharpe": sharpe, "sortino": sortino, "hit_rate": hit, "avg": float(avg), "std": float(std)}

def build_report(out_dir):
    # aggregated report over scenario subdirs if present
    scenarios = [d for d in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, d))]
    if not scenarios:
        return  # no data
    pdf_path = os.path.join(out_dir, "report.pdf")
    with PdfPages(pdf_path) as pdf:
        # Summary page
        plt.figure(); plt.axis('off')
        plt.text(0.05, 0.95, "Scenario Backtest Report", va='top', ha='left')
        pdf.savefig(); plt.close()

        for sc in scenarios:
            sc_dir = os.path.join(out_dir, sc)
            eq_path = os.path.join(sc_dir, "equity.csv")
            ret_path = os.path.join(sc_dir, "returns.csv")
            if not (os.path.exists(eq_path) and os.path.exists(ret_path)):
                continue
            xs, equity = _read_series(eq_path)
            _, rets = _read_series(ret_path)
            metrics = _metrics_from_returns(rets)

            # Equity curve page per scenario
            plt.figure()
            plt.plot(xs, equity)
            plt.title(f"Equity Curve — {sc}")
            plt.xlabel("Step"); plt.ylabel("P&L")
            plt.tight_layout(); pdf.savefig(); plt.close()

            # Returns hist per scenario
            plt.figure()
            plt.hist(rets, bins=30)
            plt.title(f"Returns Distribution — {sc}")
            plt.xlabel("Return"); plt.ylabel("Frequency")
            plt.tight_layout(); pdf.savefig(); plt.close()

            # Metrics page per scenario
            plt.figure(); plt.axis('off')
            lines = [
                f"Scenario: {sc}",
                f"Sharpe:  {metrics['sharpe']:.3f}",
                f"Sortino: {metrics['sortino']:.3f}",
                f"Hit rate: {metrics['hit_rate']:.2%}",
                f"Mean ret: {metrics['avg']:.6f}",
                f"Std ret:  {metrics['std']:.6f}",
            ]
            # add trade summary if exists
            ts = os.path.join(sc_dir, 'trades.csv')
            tsumm = summarize_trades(ts) if os.path.exists(ts) else {}
            if tsumm:
                lines.append("")
                lines.append("Trade Summary")
                for k in ['trades','turnover_qty','vwap','eff_vwap','maker_qty','taker_qty','taker_fee_total','maker_fee_total']:
                    lines.append(f"{k}: {tsumm.get(k,0)}")
            plt.text(0.05, 0.95, "\n".join(lines), va='top', ha='left')
            plt.tight_layout(); pdf.savefig(); plt.close()

    # write aggregate metrics json
    agg = {}
    for sc in scenarios:
        sc_dir = os.path.join(out_dir, sc)
        ret_path = os.path.join(sc_dir, "returns.csv")
        if not os.path.exists(ret_path): continue
        _, rets = _read_series(ret_path)
        agg[sc] = _metrics_from_returns(rets)
    with open(os.path.join(out_dir, "metrics_by_scenario.json"), "w") as f:
        json.dump(agg, f, indent=2)
