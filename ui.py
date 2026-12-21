import datetime as dt
import streamlit as st
import requests

st.title('Electricity price predicter')

# input fields
st.sidebar.header("Time and Weather Information")
date = st.sidebar.date_input("Date", dt.date.today() + dt.timedelta(days=1))
hour = st.sidebar.selectbox("Hour (Finnish time)", list(range(24)), index=18, format_func=lambda h: f"{h:02d}:00")
temp = st.sidebar.slider("Temperature (°C)", -40, 40, 0)
wind = st.sidebar.slider("Wind Speed (m/s)", 0, 30, 5)

# predict button
if st.button('Predict Electricity Price'):
    input_data = {
        "time": f"{date.isoformat()}T{hour:02d}:00:00",
        "temp": temp,
        "wind": wind,
    }

# send input data to the FastAPI prediction endpoint
    response = requests.post("http://localhost:8000/predict", json=input_data)
    #new lines from latest update
    if response.status_code != 200:
        st.error(response.json().get("detail", "Error occurred during prediction."))
        st.stop()
    result = response.json()

    # extract estimated price from response
    price = result["prediction"]["estimated_price"]
    
    # display result
    st.metric(label="Predicted Price", value=f"{price} s/kWh")
    st.write(f"Range: {result['prediction']['range']['min']} - {result['prediction']['range']['max']} s/kWh")

    #new lines from latest update
    feats = result["meta"]["features"]
    st.write(f"Hinta 24 h sitten: {feats['price_lag_24']:.2f} c/kWh · "
               f"7 vrk sitten: {feats['price_lag_168']:.2f} c/kWh")