Sales Demand Forecasting
A machine learning project that predicts daily sales for the next 30 days for any store and item.

Problem
Stores need to know how much stock to keep. If they keep too much, money is wasted. If they keep too little, customers go back empty-handed. Forecasting future demand helps in planning stock in advance.

Dataset
Store Item Demand Forecasting dataset (Kaggle)
913,000 rows, daily sales from 2013 to 2017
10 stores and 50 items
Columns: date, store, item, sales
Approach
Checked the data, no missing values found
Plotted monthly sales and found seasonality and a growing trend
Created date features: year, month, day, day of week, week of year
Created lag features: sales 7 days ago and 28 days ago
Created rolling mean features: average sales of the past 7 and 28 days
Split the data by time, not randomly. Train before Oct 2017, test after Oct 2017, so the model never sees the future
Trained a LightGBM regression model
Built a Streamlit app that forecasts the next 30 days, one day at a time, using its own previous predictions to build the next day's lag features
Result
Model	MAE	RMSE
Baseline (last week's sale as prediction)	9.08	-
LightGBM (final)	5.91	7.65
Average daily sale is about 52, so the model is wrong by only about 6 units on average. It reduced the error by about 35% compared to the baseline.

The most important feature was rolling_mean_28, the average sale of the past 28 days.

I also tried adding lag_14, weekend and month start/end features, but the MAE stayed almost the same (5.915), so I kept the simpler model.

Live App
Try the app here: https://sales-demand-forecasting-lfnphnepwbxpjjyhneqjey.streamlit.app/

Select a store and an item, see the last 90 days of sales, click Predict and get the forecast for the next 30 days with a chart and a table.

How to Run
Clone the repo
git clone https://github.com/us565011-cyber/sales-demand-forecasting.git
cd sales-demand-forecasting
Install the requirements
pip install -r requirements.txt
Run the app
streamlit run app.py
Tech Used
Python, Pandas, LightGBM, Scikit-learn, Streamlit

Files
app.py - Streamlit app
forecast_model.pkl - trained LightGBM model
forecast_features.pkl - list of features used in training
history.csv - last 90 days of sales for each store and item, used to build lag features in the app
requirements.txt - libraries needed# sales-demand-forecasting
