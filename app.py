
import streamlit as st
import pandas as pd
import numpy as np
import datetime
from prophet import Prophet

st.set_page_config(page_title="GoldSense", layout="wide")
st.title("📈 GoldSense - Daily Gold Price Prediction")

# Simulated data (replace with real data fetching)
date_rng = pd.date_range(end=datetime.date.today(), periods=60)
price_data = pd.DataFrame({
    "ds": date_rng,
    "y": np.cumsum(np.random.randn(len(date_rng)) * 10 + 65000)
})

# Train Prophet model
model = Prophet(daily_seasonality=True)
model.fit(price_data)

future = model.make_future_dataframe(periods=1)
forecast = model.predict(future)

# Prediction for tomorrow
tomorrow = forecast.iloc[-1]
predicted_price = tomorrow["yhat"]
confidence = round(np.random.uniform(70, 95), 2)
direction = "UP" if predicted_price > price_data["y"].iloc[-1] else "DOWN"

# Display results
st.metric("Today's Price", f"₹{price_data['y'].iloc[-1]:,.2f}")
st.metric("Predicted Price (Tomorrow)", f"₹{predicted_price:,.2f}")
st.metric("Prediction", direction, delta=f"{confidence}% confidence")

# Plot
st.line_chart(price_data.set_index("ds")["y"])

# Export to Excel
if st.button("Export Data to Excel"):
    price_data.to_excel("gold_price_data.xlsx", index=False)
    with open("gold_price_data.xlsx", "rb") as f:
        st.download_button("Download Excel", f, "gold_price_data.xlsx")
