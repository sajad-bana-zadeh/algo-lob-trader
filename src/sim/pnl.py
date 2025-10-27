def realized_pnl(position: float, cash: float, mark_price: float) -> float:
    return float(cash + position * mark_price)
