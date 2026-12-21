import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sales Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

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
st.caption("Upload your own sales data or use demo data. The model will forecast the next 30 days of sales.")
st.divider()

@st.cache_resource
def load_model():
    model = joblib.load("forecast_model.pkl")
    features = joblib.load("forecast_features.pkl")
    return model, list(features)

@st.cache_data
def load_history():
    df = pd.read_csv("history.csv", parse_dates=["date"])
    return df

model, features = load_model()
features = ['store','item','year','month','day','dayofweek','weekofyear','lag_7','lag_28','rolling_mean_7','rolling_mean_28']

# Sidebar - Choose data source
with st.sidebar:
    st.header("📂 Choose Data Source")
    data_source = st.radio(
        "Where should the data come from?",
        ["Demo Data", "Upload My CSV"]
    )

    uploaded_file = None
    if data_source == "Upload My CSV":
        uploaded_file = st.file_uploader("Upload your sales CSV", type=["csv"])
        st.caption("Your CSV must contain these 4 columns:")
        st.code("date,store,item,sales\n2026-12-01,1,1,20\n2026-12-02,1,1,25")

    st.divider()

# Load data - demo or user uploaded
if data_source == "Demo Data":
    history = load_history()
else:
    if uploaded_file is None:
        st.info("👈 Please upload your CSV file from the left sidebar to continue.")
        st.subheader("Your CSV should look like this:")
        sample = pd.DataFrame({
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "store": [1, 1, 1],
            "item": [1, 1, 1],
            "sales": [20, 25, 18]
        })
        st.dataframe(sample, hide_index=True)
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

# Sidebar - Store / Item selection
store_list = sorted(history["store"].unique().tolist())
item_list = sorted(history["item"].unique().tolist())

with st.sidebar:
    st.header("⚙️ Selection")
    store = st.selectbox("🏪 Store", store_list)
    item = st.selectbox("📦 Item", item_list)
    st.divider()
    st.info("Select a Store and Item, then click the Predict button.")
    predict_btn = st.button("🔮 Predict Next 30 Days", use_container_width=True, type="primary")

# Data for selected store-item
data_all = (
    history[(history["store"] == store) & (history["item"] == item)]
    .sort_values("date")
)
data = data_all.tail(90)

if data.empty:
    st.warning("No data found for this Store-Item combination.")
    st.stop()

if len(data_all) < 35:
    st.warning(f"Only {len(data_all)} days of data found for this Store-Item. At least 35 days are required for forecasting.")
    st.stop()

# Summary cards
st.subheader(f"🏪 Store {store}  |  📦 Item {item}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last Day Sales", int(data.iloc[-1]["sales"]))
c2.metric("Last 7 Days Average", round(data.tail(7)["sales"].mean(), 1))
c3.metric("Last 30 Days Average", round(data.tail(30)["sales"].mean(), 1))
c4.metric("Last 90 Days Maximum", int(data["sales"].max()))

st.divider()

st.subheader("📊 Last 90 Days Sales")
st.line_chart(data.set_index("date")["sales"], height=320, color="#ff4b4b")

# Prediction
if predict_btn:
    sales = data_all["sales"].astype(float).tolist()
    last_date = data_all["date"].max()
    rows = []

    with st.spinner("Running forecast model..."):
        for i in range(1, 31):
            d = last_date + pd.Timedelta(days=i)

            row = {
                "store": store,
                "item": item,
                "year": d.year,
                "month": d.month,
                "day": d.day,
                "dayofweek": d.dayofweek,
                "weekofyear": int(d.isocalendar().week),
                "lag_7": sales[-7],
                "lag_28": sales[-28],
                "rolling_mean_7": sum(sales[-13:-6]) / 7,
                "rolling_mean_28": sum(sales[-34:-6]) / 28,
            }

            X = pd.DataFrame([row])[features]
            pred = float(model.predict(X)[0])
            pred = max(0.0, pred)

            sales.append(pred)
            rows.append({"date": d, "predicted_sales": round(pred, 2)})

    result = pd.DataFrame(rows)

    st.divider()
    st.success("✅ Forecast generated successfully!")

    f1, f2, f3 = st.columns(3)
    f1.metric("Next 30 Days Total", int(result["predicted_sales"].sum()))
    f2.metric("Daily Average", round(result["predicted_sales"].mean(), 1))
    f3.metric("Highest Day", round(result["predicted_sales"].max(), 1))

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

st.divider()
st.caption("🤖 Model: Machine Learning | Data Source: Demo or User Upload | Forecast Horizon: Next 30 Days")
