"""Weekly Random Forest forecast. All lags are >= 8 weeks, so no recursion or leakage."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

H = 8
FEATURES = ["store", "item", "weekofyear", "month", "year", "lag8", "lag52", "roll8"]

def make_features(df):
    weeks = df.groupby(["store", "item", pd.Grouper(key="date", freq="W-SUN")]).sales.agg(["sum", "count"])
    full = weeks[weeks["count"] == 7]["sum"]  # complete weeks only
    wide = full.unstack(["store", "item"]).asfreq("W-SUN")
    if len(wide) < 70:
        raise ValueError("Forecasting needs at least 70 complete weeks of history.")
    last = wide.index[-1]
    wide = wide.reindex(pd.date_range(wide.index[0], periods=len(wide) + H, freq="W-SUN", name="date"))
    parts = {"sales": wide, "lag8": wide.shift(H), "lag52": wide.shift(52),
             "roll8": wide.shift(H).rolling(8).mean()}
    data = pd.concat({k: v.stack(["store", "item"], future_stack=True) for k, v in parts.items()}, axis=1)
    data = data.reset_index().dropna(subset=["lag8", "lag52", "roll8"])
    data["weekofyear"] = data.date.dt.isocalendar().week.astype(int)
    data["month"], data["year"] = data.date.dt.month, data.date.dt.year
    return data, last

def fit(train):
    model = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, max_samples=0.7,
                                  random_state=42, n_jobs=-1)
    return model.fit(train[FEATURES], train.sales)

def run_forecast(df):
    data, last = make_features(df)
    history = data[data.date <= last].dropna(subset=["sales"])
    cutoff = last - pd.Timedelta(weeks=H)
    train, test = history[history.date <= cutoff], history[history.date > cutoff].copy()
    test["predicted"] = fit(train).predict(test[FEATURES])
    test["baseline"] = test.lag52  # same week last year
    metrics = pd.DataFrame([{"model": name,
                             "MAE": mean_absolute_error(test.sales, test[col]),
                             "RMSE": np.sqrt(mean_squared_error(test.sales, test[col]))}
                            for name, col in [("Random Forest", "predicted"), ("Baseline (last year)", "baseline")]])
    future = data[data.date > last].copy()
    future["forecast"] = fit(history).predict(future[FEATURES])  # refit on all history
    return history, test, future[["date", "store", "item", "forecast"]], metrics

def save_outputs(test, future, metrics, folder):
    folder.mkdir(exist_ok=True)
    future.to_csv(folder / "forecast_8_weeks.csv", index=False)
    metrics.to_csv(folder / "model_metrics.csv", index=False)
    total = test.groupby("date")[["sales", "predicted"]].sum()
    ax = total.plot(figsize=(9, 4), color=["#10203F", "#2457D6"], title="Holdout: actual vs predicted")
    ax.figure.tight_layout()
    ax.figure.savefig(folder / "actual_vs_predicted.png", dpi=150)
    plt.close(ax.figure)
