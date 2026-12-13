<div align="center">

# 📊 Retail Analytics & Demand Forecasting

**Turn daily sales history into trends, 8-week forecasts and restock advice.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)

[Features](#-features) • [Quick start](#-quick-start) • [How it works](#-how-it-works) • [Screenshots](#-screenshots)

</div>

---

## 🎯 Overview
Retailers need to know what sold, what will sell and what to reorder. This project answers all three in one interactive dashboard, using the Kaggle [Store Item Demand Forecasting](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data) dataset.

## ✨ Features

| Page | What you get |
|---|---|
| 🏠 **Overview** | KPIs, monthly trend, weekday pattern, data quality checks |
| 📈 **Sales Analytics** | Weekly and monthly trends, store comparison |
| 📦 **Product Performance** | Top and bottom 10, store × product heatmap |
| 🔮 **Demand Forecasting** | 8-week forecast, actual vs predicted, MAE and RMSE |
| 🧾 **Inventory** | Low-stock flags, order quantities, CSV download |

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| Data | pandas, NumPy, SQLite |
| Modelling | scikit-learn |
| Visuals | Plotly, Matplotlib |
| App | Streamlit |

## 🚀 Quick start

**1. Create a virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add the data:** download `train.csv` from Kaggle (sign in and accept the rules) into `data/`.

**4. Run from the project folder**
```bash
streamlit run dashboard/app.py
```

## 🧠 How it works

```mermaid
flowchart LR
    A[train.csv] --> B[Clean and validate] --> C[(SQLite)]
    C --> D[Sales analytics]
    C --> E[Weekly features] --> F[Random Forest] --> G[8-week forecast] --> H[Inventory advice]
```

- **Features:** calendar, store, product, and sales lags of at least 8 weeks, which avoids leakage.
- **Evaluation:** the last 8 complete weeks are held out and compared with a same-week-last-year baseline.
- **Forecast:** the model is refit on all history before predicting ahead.
- **Reorder point:** `lead-time demand + z × holdout RMSE × √lead time`

> [!IMPORTANT]
> The dataset has **no stock levels**. Stock is an illustrative assumption unless you upload a CSV with `store, item, stock`.

## 📁 Project structure
```text
├── dashboard/app.py        # Streamlit interface
├── src/
│   ├── data_cleaning.py    # Load, validate, store
│   ├── data_analysis.py    # KPIs and aggregations
│   ├── forecasting.py      # Model and evaluation
│   └── inventory.py        # Restock rules
├── data/  database/  outputs/  screenshots/
└── requirements.txt
```

## 📸 Screenshots
Save your captures in `screenshots/`, then remove the comment markers below.

<!--
![Overview](screenshots/overview.png)
![Forecasting](screenshots/forecasting.png)
![Inventory](screenshots/inventory.png)
-->

## 🔭 Future improvements
- Rolling-origin cross-validation
- Holiday and promotion features
- Prediction intervals
