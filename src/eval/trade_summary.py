
import csv, os

def summarize_trades(trades_path: str) -> dict:
    if not os.path.exists(trades_path):
        return {}
    n=0
    notional = 0.0
    eff_notional = 0.0
    qty_sum = 0.0
    maker_qty = 0.0
    taker_qty = 0.0
    taker_fee = 0.0
    maker_fee = 0.0
    with open(trades_path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            n += 1
            price = float(row["price"])
            eff_price = float(row.get("eff_price", price))
            qty = float(row["qty"])
            qty_sum += abs(qty)
            notional += price * qty
            eff_notional += eff_price * qty
            taker_fee += float(row.get("taker_fee", 0.0))
            maker_fee += float(row.get("maker_fee", 0.0))
            if row.get("maker_is_ours","False") in ("True","true","1"): maker_qty += qty
            if row.get("taker_is_ours","False") in ("True","true","1"): taker_qty += qty
    vwap = (notional / qty_sum) if qty_sum else 0.0
    eff_vwap = (eff_notional / qty_sum) if qty_sum else 0.0
    return {
        "trades": n,
        "turnover_qty": qty_sum,
        "vwap": vwap,
        "eff_vwap": eff_vwap,
        "maker_qty": maker_qty,
        "taker_qty": taker_qty,
        "taker_fee_total": taker_fee,
        "maker_fee_total": maker_fee,
    }
