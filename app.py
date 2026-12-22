import streamlit as st
import pandas as pd
import numpy as np
import datetime
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="India Top 10 City AQI Forecaster", layout="wide")

# Top 10 Indian Cities
cities = [
    "Delhi", "Mumbai", "Kolkata", "Bengaluru", "Chennai",
    "Hyderabad", "Pune", "Ahmedabad", "Surat", "Jaipur"
]

# Base values of AQI and pollutants for simulation
city_bases = {
    "Delhi": {"aqi": 320, "pm25": 180, "pm10": 280, "no2": 45, "so2": 15, "co": 1.8, "o3": 60, "temp": 28},
    "Mumbai": {"aqi": 140, "pm25": 65, "pm10": 110, "no2": 30, "so2": 10, "co": 0.9, "o3": 40, "temp": 31},
    "Kolkata": {"aqi": 180, "pm25": 95, "pm10": 160, "no2": 35, "so2": 12, "co": 1.2, "o3": 45, "temp": 30},
    "Bengaluru": {"aqi": 75, "pm25": 25, "pm10": 55, "no2": 15, "so2": 6, "co": 0.5, "o3": 30, "temp": 24},
    "Chennai": {"aqi": 90, "pm25": 35, "pm10": 65, "no2": 18, "so2": 8, "co": 0.6, "o3": 35, "temp": 32},
    "Hyderabad": {"aqi": 120, "pm25": 55, "pm10": 95, "no2": 22, "so2": 9, "co": 0.8, "o3": 38, "temp": 29},
    "Pune": {"aqi": 110, "pm25": 48, "pm10": 85, "no2": 20, "so2": 7, "co": 0.7, "o3": 35, "temp": 27},
    "Ahmedabad": {"aqi": 210, "pm25": 115, "pm10": 195, "no2": 38, "so2": 14, "co": 1.5, "o3": 50, "temp": 33},
    "Surat": {"aqi": 135, "pm25": 60, "pm10": 105, "no2": 25, "so2": 11, "co": 0.9, "o3": 42, "temp": 32},
    "Jaipur": {"aqi": 165, "pm25": 85, "pm10": 150, "no2": 28, "so2": 10, "co": 1.1, "o3": 48, "temp": 30}
}

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "#009966"
    elif aqi <= 100:
        return "Satisfactory", "#58B947"
    elif aqi <= 200:
        return "Moderate", "#FFDE33"
    elif aqi <= 300:
        return "Poor", "#FF9933"
    elif aqi <= 400:
        return "Very Poor", "#CC0033"
    else:
        return "Severe", "#7E0023"

@st.cache_resource
def load_delhi_model():
    return joblib.load("sarimax_delhi.pkl")

def generate_7day_forecast(city):
    dates = [datetime.date.today() + datetime.timedelta(days=i) for i in range(1, 8)]

    # Use the trained SARIMAX model for Delhi predictions
    if city == "Delhi":
        try:
            model = load_delhi_model()
            forecast = model.forecast(steps=7)
            base = city_bases[city]
            np.random.seed(42)
            data = []
            for i, date in enumerate(dates):
                aqi_val = int(max(10, forecast[i]))
                factor = aqi_val / base["aqi"]
                row = {
                    "Date": date.strftime("%Y-%m-%d"),
                    "AQI": aqi_val,
                    "PM2.5": round(base["pm25"] * factor, 1),
                    "PM10": round(base["pm10"] * factor, 1),
                    "NO2": round(base["no2"] * factor, 1),
                    "SO2": round(base["so2"] * factor, 1),
                    "CO": round(base["co"] * factor, 2),
                    "O3": round(base["o3"] * factor, 1),
                    "Temp (°C)": round(base["temp"] + np.random.uniform(-2, 2), 1)
                }
                data.append(row)
            return pd.DataFrame(data), "SARIMAX Model (DELHI2025 Trained)"
        except Exception:
            pass

    # Fallback simulation for other cities or if model loading fails
    base = city_bases[city]
    np.random.seed(cities.index(city))
    data = []
    for i, date in enumerate(dates):
        factor = 1 + 0.05 * np.sin(i * 0.8) + np.random.uniform(-0.08, 0.08)
        row = {
            "Date": date.strftime("%Y-%m-%d"),
            "AQI": int(base["aqi"] * factor),
            "PM2.5": round(base["pm25"] * factor, 1),
            "PM10": round(base["pm10"] * factor, 1),
            "NO2": round(base["no2"] * factor, 1),
            "SO2": round(base["so2"] * factor, 1),
            "CO": round(base["co"] * factor, 2),
            "O3": round(base["o3"] * factor, 1),
            "Temp (°C)": round(base["temp"] + np.random.uniform(-2, 2), 1)
        }
        data.append(row)
    return pd.DataFrame(data), "Baseline Trend Simulation"

# --- UI Layout ---
st.title("🇮🇳 India Top 10 City 7-Day AQI Forecaster")
st.markdown("Interactive air quality and pollutant forecasting dashboard.")

selected_city = st.sidebar.selectbox("Select City", cities)
df_forecast, model_source = generate_7day_forecast(selected_city)

st.sidebar.info(f"**Forecast Engine:** {model_source}")

# Top KPI Cards for Tomorrow (Day 1)
tomorrow = df_forecast.iloc[0]
category, color = get_aqi_category(tomorrow["AQI"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Tomorrow's Predicted AQI", f"{tomorrow['AQI']}", category)
col2.metric("PM2.5 (µg/m³)", f"{tomorrow['PM2.5']}")
col3.metric("PM10 (µg/m³)", f"{tomorrow['PM10']}")
col4.metric("Temperature", f"{tomorrow['Temp (°C)']} °C")

# Line Chart for 7-Day AQI Trend
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df_forecast["Date"],
    y=df_forecast["AQI"],
    mode="lines+markers",
    name="Predicted AQI",
    line=dict(color="#1f77b4", width=3),
    marker=dict(size=8)
))
fig.update_layout(
    title=f"7-Day AQI Forecast Trend — {selected_city}",
    xaxis_title="Date",
    yaxis_title="AQI",
    hovermode="x unified",
    template="plotly_white"
)
st.plotly_chart(fig, use_container_width=True)

# Detailed Pollutant Table
st.subheader(f"Detailed 7-Day Pollutant Breakdown ({selected_city})")
st.dataframe(df_forecast, use_container_width=True, hide_index=True)
