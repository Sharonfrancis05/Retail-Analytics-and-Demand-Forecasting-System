"""Sales KPIs and aggregations."""

def kpis(df):
    return {"Total units sold": f"{df.sales.sum():,.0f}",
            "Average daily sales": f"{df.groupby('date').sales.sum().mean():,.0f}",
            "Stores": df.store.nunique(), "Products": df["item"].nunique()}

def trend(df, freq):
    """freq: 'W-SUN' (weekly) or 'MS' (monthly). Edge periods may be partial."""
    return df.resample(freq, on="date").sales.sum().reset_index()

def totals(df, by):
    out = df.groupby(by).sales.agg(units="sum", avg_daily="mean").reset_index()
    return out.sort_values("units", ascending=False).round(1)

def weekday_pattern(df):
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily = df.groupby("date").sales.sum()
    return daily.groupby(daily.index.day_name()).mean().reindex(days).reset_index(name="sales")
