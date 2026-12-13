import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data_analysis as da
from src.data_cleaning import load_data, save_table
from src.forecasting import run_forecast, save_outputs
from src.inventory import recommend

st.set_page_config("Retail Analytics", "📊", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.5rem;max-width:1300px}
[data-testid="stMetric"]{background:#fff;border:1px solid #E3E9F4;border-radius:12px;
padding:16px 20px;box-shadow:0 4px 14px rgba(16,32,63,.07)}
h1,h2,h3{letter-spacing:-.02em}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading and cleaning data...")
def get_data():
    return load_data()

@st.cache_resource(show_spinner="Training the forecasting model (first run only)...")
def get_forecast(_df):
    history, test, future, metrics = run_forecast(_df)
    save_outputs(test, future, metrics, ROOT / "outputs")
    save_table(future, "forecasts")
    return history, test, future, metrics

def chart(fig):
    fig.update_layout(template="plotly_white", font_color="#10203F", margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width='stretch')

def table(df):
    st.dataframe(df, width='stretch', hide_index=True)

def line(df, x, y, title):
    chart(px.line(df, x=x, y=y, title=title, color_discrete_sequence=["#2457D6", "#10203F"]))

def bar(df, x, y, title, **kw):
    chart(px.bar(df, x=x, y=y, title=title, color_discrete_sequence=["#2457D6"], **kw))

try:
    df, report = get_data()
except Exception as err:
    st.error(str(err))
    st.stop()

pages = {"🏠 Overview": "The business at a glance and data quality checks.",
         "📈 Sales Analytics": "Trends over time and store comparisons.",
         "📦 Product Performance": "Best and weakest selling products.",
         "🔮 Demand Forecasting": "Eight weeks ahead, tested against recent actual sales.",
         "🧾 Inventory Recommendations": "What to restock, based on forecast demand."}
page = st.sidebar.radio("Navigate", list(pages))
stores = st.sidebar.multiselect("Store", sorted(df.store.unique()), placeholder="All stores")
items = st.sidebar.multiselect("Product", sorted(df["item"].unique()), placeholder="All products")

def pick(data):
    if stores:
        data = data[data.store.isin(stores)]
    if items:
        data = data[data["item"].isin(items)]
    return data

st.title(page.split(" ", 1)[1])
st.caption(pages[page])

if any(k in page for k in ["Overview", "Sales", "Product"]):
    lo, hi = df.date.min().date(), df.date.max().date()
    dates = st.sidebar.date_input("Date range", (lo, hi), lo, hi)
    view = pick(df)
    if len(dates) == 2:
        view = view[view.date.between(*map(pd.Timestamp, dates))]
    if view.empty:
        st.info("No sales match these filters. Widen the date range or selection.")
        st.stop()
    if "Overview" in page:
        for col, (name, value) in zip(st.columns(4), da.kpis(view).items()):
            col.metric(name, value)
        line(da.trend(view, "MS"), "date", "sales", "Monthly units sold")
        left, right = st.columns(2)
        with left:
            bar(da.weekday_pattern(view), "date", "sales", "Average sales by weekday")
        with right:
            st.subheader("Data quality (full file)")
            table(pd.DataFrame(report.items(), columns=["Check", "Rows"]))
    elif "Sales" in page:
        line(da.trend(view, "W-SUN"), "date", "sales", "Weekly sales (first and last week may be partial)")
        line(da.trend(view, "MS"), "date", "sales", "Monthly sales")
        perf = da.totals(view, "store")
        bar(perf.astype({"store": str}), "store", "units", "Units by store")
        table(perf)
    else:
        perf = da.totals(view, "item")
        for col, data, title in zip(st.columns(2), [perf.head(10), perf.tail(10)], ["Top 10", "Bottom 10"]):
            with col:
                bar(data.astype({"item": str}), "item", "units", f"{title} products")
        chart(px.imshow(view.pivot_table("sales", "store", "item", "mean"), aspect="auto",
                        color_continuous_scale="Blues", title="Average daily sales: store by product"))
        table(perf)
    st.stop()

try:
    history, test, future, metrics = get_forecast(df)
except Exception as err:
    st.error(f"Forecasting failed: {err}")
    st.stop()

if "Forecasting" in page:
    if pick(future).empty:
        st.info("No forecast for this selection. It may lack enough history.")
        st.stop()
    st.subheader("Model accuracy, last 8 weeks (all stores and products)")
    for col, row in zip(st.columns(2), metrics.itertuples()):
        col.metric(row.model, f"MAE {row.MAE:,.1f}", f"RMSE {row.RMSE:,.1f}", delta_color="off")
    st.caption("Errors are in units per store-product per week. Lower is better.")
    actual = pick(test).groupby("date")[["sales", "predicted", "baseline"]].sum().reset_index()
    line(actual, "date", ["sales", "predicted", "baseline"], "Actual vs predicted")
    past = pick(history).groupby("date").sales.sum().tail(52).rename("Actual")
    ahead = pick(future).groupby("date").forecast.sum().rename("Forecast")
    line(pd.concat([past, ahead], axis=1).reset_index(), "date", ["Actual", "Forecast"], "Next 8 weeks")
    table(pick(future).round(0))
else:
    st.warning("The Kaggle data has no stock levels. Stock below is an assumption unless you upload your own.")
    a, b, c = st.columns(3)
    cover = a.slider("Assumed stock (weeks of recent sales)", 0.0, 12.0, 3.0, 0.5)
    lead = b.slider("Lead time (weeks)", 1, 8, 2)
    z = c.select_slider("Safety factor (z)", [1.28, 1.65, 2.33], 1.65)
    upload = st.file_uploader("Optional stock CSV (store, item, stock)", type="csv")
    try:
        inv = recommend(history, test, future, cover, lead, z, pd.read_csv(upload) if upload else None)
    except Exception as err:
        st.error(str(err))
        st.stop()
    save_table(inv, "inventory")
    inv = pick(inv)
    a, b, c = st.columns(3)
    a.metric("Low stock", int((inv.status == "Low stock").sum()))
    b.metric("Sufficient stock", int((inv.status == "Sufficient").sum()))
    c.metric("Suggested order units", f"{inv.order_qty.sum():,.0f}")
    status = st.radio("Show", ["All", "Low stock", "Sufficient"], horizontal=True)
    shown = inv if status == "All" else inv[inv.status == status]
    table(shown)
    st.download_button("Download recommendations", shown.to_csv(index=False), "inventory.csv")
