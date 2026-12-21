import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sales Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Sales Demand Forecasting")
st.caption("Store aur Item select karo, model next 30 days ki sales predict karega.")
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
history = load_history()

# User input
store = st.selectbox("Store", list(range(1, 11)))
item = st.selectbox("Item", list(range(1, 51)))

# Selected store-item ka data
data = (
    history[(history["store"] == store) & (history["item"] == item)]
    .sort_values("date")
    .tail(90)
)

if data.empty:
    st.warning("Is Store-Item ka data nahi mila.")
    st.stop()

# Last 90 din ka chart
st.subheader("Last 90 days sales")
st.line_chart(data.set_index("date")["sales"])

# Predict button
if st.button("Predict"):
    sales = data["sales"].astype(float).tolist()  # asli history
    last_date = data["date"].max()
    rows = []

    for i in range(1, 31):
        d = last_date + pd.Timedelta(days=i)

        # pichhle data (history + ab tak ki prediction) se features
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

        X = pd.DataFrame([row])[features]  # same order jo pkl me hai
        pred = float(model.predict(X)[0])
        pred = max(0.0, pred)  # negative ho to 0

        sales.append(pred)  # agle din ke liye prediction jod do
        rows.append({"date": d, "predicted_sales": round(pred, 2)})

    result = pd.DataFrame(rows)

    st.subheader("Next 30 days forecast")
    st.line_chart(result.set_index("date")["predicted_sales"])
    st.dataframe(result, use_container_width=True)
