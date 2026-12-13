"""Load, validate and clean sales data, cached in SQLite."""
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = Path(os.getenv("RETAIL_DATA", ROOT / "data" / "train.csv"))
DB = Path(os.getenv("RETAIL_DB", ROOT / "database" / "retail.db"))
KEYS = ["date", "store", "item"]

def clean(raw):
    missing = set(KEYS + ["sales"]) - set(raw.columns)
    if missing:
        raise ValueError(f"train.csv is missing columns: {sorted(missing)}")
    df = raw[KEYS + ["sales"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["store", "item", "sales"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    report = {"Rows read": len(df), "Rows with missing/invalid values": int(df.isna().any(axis=1).sum())}
    df = df.dropna()
    report["Negative sales rows"] = int((df.sales < 0).sum())
    df = df[df.sales >= 0]
    report["Duplicate date-store-item rows"] = int(df.duplicated(KEYS).sum())
    df = df.drop_duplicates(KEYS).astype({"store": int, "item": int})
    report["Rows kept"] = len(df)
    if df.empty:
        raise ValueError("No valid rows remain after cleaning.")
    return df.sort_values(KEYS), report

def load_data():
    if not CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found at {CSV}. Download train.csv from "
            "https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data "
            "(sign in and accept the rules) and place it in the data/ folder.")
    df, report = clean(pd.read_csv(CSV))
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB)) as con:
        df.to_sql("sales", con, if_exists="replace", index=False)
        df = pd.read_sql("SELECT * FROM sales", con, parse_dates=["date"])
    return df, report

def save_table(df, name):
    with closing(sqlite3.connect(DB)) as con:
        df.to_sql(name, con, if_exists="replace", index=False)
