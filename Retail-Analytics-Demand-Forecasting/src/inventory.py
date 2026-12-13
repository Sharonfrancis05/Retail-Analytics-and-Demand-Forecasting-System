"""Inventory advice. Stock levels are ASSUMPTIONS unless a stock file is supplied."""
import numpy as np
import pandas as pd

def recommend(history, test, future, cover=3.0, lead=2, z=1.65, stock=None):
    keys = ["store", "item"]
    recent = history.sort_values("date").groupby(keys).tail(4).groupby(keys).sales.mean()
    error = test.assign(e=(test.sales - test.predicted) ** 2).groupby(keys).e.mean() ** 0.5
    ordered = future.sort_values("date")
    out = pd.DataFrame({
        "forecast_8w": ordered.groupby(keys).forecast.sum(),
        "lead_demand": ordered.groupby(keys).head(lead).groupby(keys).forecast.sum()})
    out["safety_stock"] = z * error * np.sqrt(lead)
    out["stock"] = recent * cover
    if stock is not None:
        if not {*keys, "stock"} <= set(stock.columns):
            raise ValueError("Stock file needs columns: store, item, stock")
        out["stock"] = stock.drop_duplicates(keys).set_index(keys).stock.reindex(out.index)
    out = out.dropna()
    out["reorder_point"] = out.lead_demand + out.safety_stock
    low = out.stock < out.reorder_point
    out["status"] = np.where(low, "Low stock", "Sufficient")
    out["order_qty"] = np.where(low, np.ceil(out.forecast_8w + out.safety_stock - out.stock).clip(lower=0), 0)
    out["advice"] = np.where(low, "Restock now", "Monitor")
    return out.round(0).reset_index().sort_values("order_qty", ascending=False)
