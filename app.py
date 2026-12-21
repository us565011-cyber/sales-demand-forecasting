import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sales Demand Forecasting", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 2rem; }
[data-testid="stMetric"] {
    background: #1e1e1e;
    border: 1px solid #333;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 Sales Demand Forecasting")
st.caption("Forecast the next 30 days of sales, check stock requirements, and explore sales data.")
st.divider()

if "history_log" not in st.session_state:
    st.session_state.history_log = []

@st.cache_resource
def load_model():
    model = joblib.load("forecast_model.pkl")
    features = joblib.load("forecast_features.pkl")
    return model, list(features)

@st.cache_data
def load_history():
    return pd.read_csv("history.csv", parse_dates=["date"])

model, features = load_model()

with st.sidebar:
    st.header("📂 Choose Data Source")
    data_source = st.radio("Where should the data come from?", ["Demo Data", "Upload My CSV"])
    uploaded_file = None
    if data_source == "Upload My CSV":
        uploaded_file = st.file_uploader("Upload your sales CSV", type=["csv"])
        st.caption("Your CSV must contain these 4 columns:")
        st.code("date,store,item,sales\n2026-12-01,1,1,20\n2026-12-02,1,1,25")
    st.divider()

if data_source == "Demo Data":
    history = load_history()
else:
    if uploaded_file is None:
        st.info("👈 Please upload your CSV file from the left sidebar to continue.")
        st.subheader("Your CSV should look like this:")
        st.dataframe(pd.DataFrame({
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "store": [1, 1, 1], "item": [1, 1, 1], "sales": [20, 25, 18]
        }), hide_index=True)
        st.warning("Note: At least 35 days of data are required for each Store-Item combination.")
        st.stop()
    try:
        history = pd.read_csv(uploaded_file, parse_dates=["date"])
    except Exception:
        st.error("Could not read the file. Please check that it is a valid CSV with a date column.")
        st.stop()
    needed = ["date", "store", "item", "sales"]
    missing = [c for c in needed if c not in history.columns]
    if missing:
        st.error(f"Missing columns in your CSV: {missing}")
        st.info("Column names must be exactly: date, store, item, sales")
        st.stop()
    history = history[needed].dropna()
    st.success(f"✅ File loaded successfully! Found {len(history)} rows.")

store_list = sorted(history["store"].unique().tolist())
item_list = sorted(history["item"].unique().tolist())

with st.sidebar:
    st.header("⚙️ Selection")
    store = st.selectbox("🏪 Store", store_list)
    item = st.selectbox("📦 Item", item_list)
    st.divider()
    st.header("📦 Stock Planning")
    current_stock = st.number_input("Current Stock Available", min_value=0, value=200, step=10)
    safety_percent = st.slider("Safety Stock (%)", 0, 50, 10)
    st.divider()
    predict_btn = st.button("🔮 Predict Next 30 Days", use_container_width=True, type="primary")

data_all = history[(history["store"] == store) & (history["item"] == item)].sort_values("date")
data = data_all.tail(90)

if data.empty:
    st.warning("No data found for this Store-Item combination.")
    st.stop()
if len(data_all) < 35:
    st.warning(f"Only {len(data_all)} days of data found. At least 35 days are required.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Forecast", "📊 Data Explorer", "🕘 Prediction History", "🤖 About Model"])

with tab1:
    st.subheader(f"🏪 Store {store}  |  📦 Item {item}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last Day Sales", int(data.iloc[-1]["sales"]))
    c2.metric("Last 7 Days Average", round(data.tail(7)["sales"].mean(), 1))
    c3.metric("Last 30 Days Average", round(data.tail(30)["sales"].mean(), 1))
    c4.metric("Last 90 Days Maximum", int(data["sales"].max()))

    st.divider()
    st.subheader("📊 Last 90 Days Sales")
    st.line_chart(data.set_index("date")["sales"], height=320, color="#ff4b4b")

    if predict_btn:
        sales = data_all["sales"].astype(float).tolist()
        last_date = data_all["date"].max()
        rows = []
        with st.spinner("Running forecast model..."):
            for i in range(1, 31):
                d = last_date + pd.Timedelta(days=i)
                row = {
                    "store": store, "item": item,
                    "year": d.year, "month": d.month, "day": d.day,
                    "dayofweek": d.dayofweek,
                    "weekofyear": int(d.isocalendar().week),
                    "is_weekend": int(d.dayofweek >= 5),
                    "lag_1": sales[-1], "lag_2": sales[-2], "lag_3": sales[-3],
                    "lag_7": sales[-7], "lag_14": sales[-14], "lag_28": sales[-28],
                    "rolling_mean_7": float(np.mean(sales[-7:])),
                    "rolling_mean_28": float(np.mean(sales[-28:])),
                    "rolling_std_7": float(np.std(sales[-7:], ddof=1)),
                    "trend_7": sales[-1] - sales[-7],
                }
                X = pd.DataFrame([row])[features]
                pred = max(0.0, float(model.predict(X)[0]))
                sales.append(pred)
                rows.append({"date": d, "predicted_sales": round(pred, 2)})

        result = pd.DataFrame(rows)
        total_forecast = int(result["predicted_sales"].sum())
        required_stock = int(total_forecast * (1 + safety_percent / 100))
        order_qty = max(0, required_stock - int(current_stock))

        st.session_state.history_log.append({
            "Store": store, "Item": item,
            "Forecast Total": total_forecast,
            "Daily Average": round(result["predicted_sales"].mean(), 1),
            "Current Stock": int(current_stock),
            "Order Quantity": order_qty,
        })
        st.session_state.last_result = result
        st.session_state.last_summary = (total_forecast, required_stock, order_qty)

    if "last_result" in st.session_state:
        result = st.session_state.last_result
        total_forecast, required_stock, order_qty = st.session_state.last_summary

        st.divider()
        st.success("✅ Forecast generated successfully!")

        f1, f2, f3 = st.columns(3)
        f1.metric("Next 30 Days Total", total_forecast)
        f2.metric("Daily Average", round(result["predicted_sales"].mean(), 1))
        f3.metric("Highest Day", round(result["predicted_sales"].max(), 1))

        st.subheader("📦 Stock Recommendation")
        s1, s2, s3 = st.columns(3)
        s1.metric("Current Stock", int(current_stock))
        s2.metric("Required Stock with Safety", required_stock)
        s3.metric("You Should Order", order_qty)

        if order_qty > 0:
            st.warning(f"⚠️ You may run out of stock. Order at least {order_qty} more units for the next 30 days.")
        else:
            st.success("✅ Your current stock is sufficient for the next 30 days.")

        st.subheader("🔮 Next 30 Days Forecast")
        st.line_chart(result.set_index("date")["predicted_sales"], height=320, color="#00c853")

        left, right = st.columns([3, 1])
        with left:
            st.dataframe(result, use_container_width=True, hide_index=True)
        with right:
            st.download_button(
                "⬇️ Download CSV",
                result.to_csv(index=False),
                file_name=f"forecast_store{store}_item{item}.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("👈 Click **Predict Next 30 Days** in the left sidebar to generate the forecast.")

with tab2:
    st.subheader("📊 Explore Your Data")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Rows", len(history))
    e2.metric("Total Stores", history["store"].nunique())
    e3.metric("Total Items", history["item"].nunique())
    e4.metric("Average Daily Sales", round(history["sales"].mean(), 1))

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("🏪 Sales by Store")
        st.bar_chart(history.groupby("store")["sales"].sum())
    with right:
        st.subheader("📦 Top 10 Items by Sales")
        st.bar_chart(history.groupby("item")["sales"].sum().sort_values(ascending=False).head(10))

    st.subheader("🗂️ Data Preview")
    st.dataframe(history.head(20), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("🕘 Prediction History")
    st.caption("Predictions made in this session are saved here.")
    if st.session_state.history_log:
        st.dataframe(pd.DataFrame(st.session_state.history_log), use_container_width=True, hide_index=True)
        if st.button("🗑️ Clear History"):
            st.session_state.history_log = []
            st.rerun()
    else:
        st.info("No predictions yet. Go to the Forecast tab and click Predict.")

with tab4:
    st.subheader("🤖 About This Model")
    st.write("This project forecasts daily sales for the next 30 days using past sales patterns.")
    a1, a2, a3 = st.columns(3)
    a1.metric("Model", "HistGradientBoosting")
    a2.metric("MAE", "5.64")
    a3.metric("Average Sales", "44.42")

    st.subheader("Features Used")
    st.write("""
    - **Calendar:** year, month, day, day of week, week of year, is weekend
    - **Lag:** sales 1, 2, 3, 7, 14 and 28 days ago
    - **Rolling:** 7-day and 28-day average, 7-day standard deviation
    - **Trend:** change in sales compared to 7 days ago
    """)

    st.subheader("How It Works")
    st.write("""
    1. Select a store and item, or upload your own sales CSV.
    2. The app reads the last 90 days of sales for that store and item.
    3. The model predicts one day at a time for the next 30 days.
    4. Based on the forecast and your current stock, the app recommends how much to order.
    """)

    st.subheader("Limitations")
    st.write("""
    - Price, discounts, festivals and weather are not used in this model.
    - The demo model is trained on 90 days of data. More data would improve accuracy.
    - Prediction history is saved only for the current session.
    """)

st.divider()
st.caption("🤖 Model: HistGradientBoosting | MAE: 5.64 | Forecast Horizon: Next 30 Days")
