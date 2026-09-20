# ============================================================
# PV MONITORING & PREDICTION DASHBOARD
# Dataset: January - June 2025
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PV Monitoring Dashboard",
    page_icon="☀️",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("☀️ PV Monitoring & Prediction Dashboard")

st.write(
    "Historical PV performance analysis and "
    "machine-learning-based power prediction."
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        "Combined_Solar_Field_Data_Jan_Jun_2025.csv"
    )

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"]
    )

    data = data.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    data["Date"] = data["Timestamp"].dt.date
    data["Hour"] = data["Timestamp"].dt.hour

    return data


data = load_data()


# ============================================================
# TRAIN RANDOM FOREST MODEL
# January-May = Training
# ============================================================

@st.cache_resource
def train_model(data):

    train_mask = data["Timestamp"].dt.month <= 5

    X_train = data.loc[
        train_mask,
        [
            "Irradiance(W/m²)",
            "Temperature(°C)",
            "Hour"
        ]
    ]

    y_train = data.loc[
        train_mask,
        "Power_Tracking(W)"
    ]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    return model


model = train_model(data)


# ============================================================
# PREDICT POWER FOR ALL DATA
# ============================================================

X_all = data[
    [
        "Irradiance(W/m²)",
        "Temperature(°C)",
        "Hour"
    ]
]

data["Predicted_Power(W)"] = model.predict(
    X_all
)

# Avoid negative predictions
data["Predicted_Power(W)"] = data[
    "Predicted_Power(W)"
].clip(lower=0)


# ============================================================
# DATE SELECTION
# ============================================================

st.sidebar.header("📅 Select Date")

available_dates = sorted(
    data["Date"].unique()
)

selected_date = st.sidebar.selectbox(
    "Choose a date:",
    available_dates
)


# ============================================================
# FILTER SELECTED DATE
# ============================================================

daily_data = data[
    data["Date"] == selected_date
].copy()


# ============================================================
# DATE DISPLAY
# ============================================================

st.subheader(
    f"📊 PV Performance — {selected_date}"
)


# ============================================================
# DAILY STATISTICS
# ============================================================

avg_irradiance = daily_data[
    "Irradiance(W/m²)"
].mean()

max_irradiance = daily_data[
    "Irradiance(W/m²)"
].max()

avg_temperature = daily_data[
    "Temperature(°C)"
].mean()

avg_voltage = daily_data[
    "Voltage_Tracking(V)"
].mean()

avg_current = daily_data[
    "Current_Tracking(A)"
].mean()

avg_actual_power = daily_data[
    "Power_Tracking(W)"
].mean()

max_actual_power = daily_data[
    "Power_Tracking(W)"
].max()

avg_predicted_power = daily_data[
    "Predicted_Power(W)"
].mean()


# ============================================================
# METRIC CARDS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "☀️ Avg Irradiance",
        f"{avg_irradiance:.2f} W/m²"
    )

with col2:

    st.metric(
        "🌡️ Avg Temperature",
        f"{avg_temperature:.2f} °C"
    )

with col3:

    st.metric(
        "⚡ Avg PV Power",
        f"{avg_actual_power:.3f} W"
    )

with col4:

    st.metric(
        "🔮 Avg Predicted Power",
        f"{avg_predicted_power:.3f} W"
    )


# ============================================================
# SECOND ROW
# ============================================================

col5, col6, col7, col8 = st.columns(4)

with col5:

    st.metric(
        "☀️ Maximum Irradiance",
        f"{max_irradiance:.2f} W/m²"
    )

with col6:

    st.metric(
        "🔋 Avg Voltage",
        f"{avg_voltage:.2f} V"
    )

with col7:

    st.metric(
        "🔌 Avg Current",
        f"{avg_current:.3f} A"
    )

with col8:

    st.metric(
        "⚡ Maximum PV Power",
        f"{max_actual_power:.3f} W"
    )


# ============================================================
# ACTUAL VS PREDICTED GRAPH
# ============================================================

st.subheader(
    "📈 Actual vs Predicted PV Power"
)

fig, ax = plt.subplots(
    figsize=(12, 5)
)

ax.plot(
    daily_data["Timestamp"],
    daily_data["Power_Tracking(W)"],
    marker="o",
    label="Actual Power"
)

ax.plot(
    daily_data["Timestamp"],
    daily_data["Predicted_Power(W)"],
    marker="x",
    label="Predicted Power"
)

ax.set_xlabel("Time")
ax.set_ylabel("PV Power (W)")

ax.set_title(
    f"Actual vs Predicted PV Power — {selected_date}"
)

ax.legend()
ax.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

st.pyplot(fig)


# ============================================================
# IRRADIANCE GRAPH
# ============================================================

st.subheader(
    "☀️ Irradiance Profile"
)

fig2, ax2 = plt.subplots(
    figsize=(12, 4)
)

ax2.plot(
    daily_data["Timestamp"],
    daily_data["Irradiance(W/m²)"],
    marker="o"
)

ax2.set_xlabel("Time")
ax2.set_ylabel(
    "Irradiance (W/m²)"
)

ax2.set_title(
    f"Solar Irradiance — {selected_date}"
)

ax2.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

st.pyplot(fig2)


# ============================================================
# TEMPERATURE GRAPH
# ============================================================

st.subheader(
    "🌡️ Temperature Profile"
)

fig3, ax3 = plt.subplots(
    figsize=(12, 4)
)

ax3.plot(
    daily_data["Timestamp"],
    daily_data["Temperature(°C)"],
    marker="o"
)

ax3.set_xlabel("Time")
ax3.set_ylabel(
    "Temperature (°C)"
)

ax3.set_title(
    f"Temperature — {selected_date}"
)

ax3.grid(True)

plt.xticks(rotation=45)

plt.tight_layout()

st.pyplot(fig3)


# ============================================================
# HOURLY DATA TABLE
# ============================================================

st.subheader(
    "📋 Hour-by-Hour PV Data"
)

display_data = daily_data[
    [
        "Timestamp",
        "Irradiance(W/m²)",
        "Temperature(°C)",
        "Voltage_Tracking(V)",
        "Current_Tracking(A)",
        "Power_Tracking(W)",
        "Predicted_Power(W)"
    ]
].copy()

display_data.columns = [
    "Time",
    "Irradiance (W/m²)",
    "Temperature (°C)",
    "Voltage (V)",
    "Current (A)",
    "Actual Power (W)",
    "Predicted Power (W)"
]

st.dataframe(
    display_data,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.subheader(
    "🤖 Machine Learning Model"
)

st.write(
    "Model: Random Forest Regression"
)

st.write(
    "Training period: January–May 2025"
)

st.write(
    "Input features: Irradiance, Temperature and Hour"
)

st.write(
    "Target: PV Power (W)"
)

st.write(
    "The model is trained using historical PV data "
    "and is used to estimate PV power for the selected date."
)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Integrated IoT-Based Monitoring, Weather-Driven "
    "Performance Prediction, and Techno-Economic Analysis "
    "of Grid-Connected Rooftop Photovoltaic Systems"
)