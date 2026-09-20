# ============================================================
# WEATHER-BASED PV POWER PREDICTION
# Location: Tejgaon, Dhaka, Bangladesh
# Model: Random Forest Regression
# ============================================================

import requests
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. LOAD HISTORICAL PV DATA
# ============================================================

data = pd.read_csv(
    "Combined_Solar_Field_Data_Jan_Jun_2025.csv"
)

print("Historical PV dataset loaded successfully!")

print(
    "Number of rows:",
    len(data)
)


# ============================================================
# 2. CONVERT TIMESTAMP
# ============================================================

data["Timestamp"] = pd.to_datetime(
    data["Timestamp"]
)

data = data.sort_values(
    "Timestamp"
).reset_index(drop=True)


# ============================================================
# 3. CREATE TIME FEATURES
# ============================================================

data["Hour"] = data["Timestamp"].dt.hour

data["Month"] = data["Timestamp"].dt.month


# ============================================================
# 4. SELECT ML INPUT FEATURES
# ============================================================

X = data[
    [
        "Irradiance(W/m²)",
        "Temperature(°C)",
        "Hour"
    ]
]


# ============================================================
# 5. SELECT TARGET VARIABLE
# ============================================================

y = data[
    "Power_Tracking(W)"
]


# ============================================================
# 6. SELECT JANUARY-MAY DATA FOR TRAINING
# ============================================================

train_mask = data["Month"] <= 5

X_train = X[train_mask]

y_train = y[train_mask]


print("\n========================================")
print("       MACHINE LEARNING TRAINING")
print("========================================")

print(
    "Training samples:",
    len(X_train)
)


# ============================================================
# 7. CREATE RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(

    n_estimators=100,

    random_state=42
)


# ============================================================
# 8. TRAIN RANDOM FOREST MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)


print(
    "Random Forest model trained successfully!"
)


# ============================================================
# 9. TEJGAON LOCATION
# ============================================================

latitude = 23.7640

longitude = 90.3889


# ============================================================
# 10. OPEN-METEO WEATHER API
# ============================================================

url = (
    "https://api.open-meteo.com/v1/forecast"
)


params = {

    "latitude": latitude,

    "longitude": longitude,

    # Bangladesh local time
    "timezone": "Asia/Dhaka",

    # 24-hour forecast
    "forecast_days": 1,

    "hourly": [

        "temperature_2m",

        "relative_humidity_2m",

        "precipitation",

        "cloud_cover",

        "wind_speed_10m",

        "shortwave_radiation"
    ]
}


# ============================================================
# 11. CONNECT TO WEATHER API
# ============================================================

response = requests.get(

    url,

    params=params,

    timeout=30
)


if response.status_code == 200:

    weather_data = response.json()

    print(
        "Weather API connected successfully!"
    )

else:

    print(
        "Weather API connection failed!"
    )

    print(
        "Status Code:",
        response.status_code
    )

    exit()


# ============================================================
# 12. CREATE WEATHER FORECAST DATAFRAME
# ============================================================

hourly = weather_data["hourly"]


forecast = pd.DataFrame({

    "Time":
        hourly["time"],

    "Temperature(°C)":
        hourly["temperature_2m"],

    "Humidity(%)":
        hourly["relative_humidity_2m"],

    "Precipitation(mm)":
        hourly["precipitation"],

    "Cloud Cover(%)":
        hourly["cloud_cover"],

    "Wind Speed(km/h)":
        hourly["wind_speed_10m"],

    "Solar Radiation(W/m²)":
        hourly["shortwave_radiation"]

})


# ============================================================
# 13. CONVERT FORECAST TIME
# ============================================================

forecast["Time"] = pd.to_datetime(

    forecast["Time"]
)


# ============================================================
# 14. EXTRACT HOUR
# ============================================================

forecast["Hour"] = (

    forecast["Time"].dt.hour

)


# ============================================================
# 15. PREPARE WEATHER DATA FOR ML MODEL
# ============================================================

prediction_input = pd.DataFrame({

    "Irradiance(W/m²)":
        forecast["Solar Radiation(W/m²)"],

    "Temperature(°C)":
        forecast["Temperature(°C)"],

    "Hour":
        forecast["Hour"]

})


# ============================================================
# 16. PREDICT PV POWER
# ============================================================

forecast["Predicted PV Power(W)"] = (

    model.predict(
        prediction_input
    )

)


# ============================================================
# 17. NIGHT-TIME PV POWER CORRECTION
# ============================================================

# When solar radiation is very low,
# PV power should be approximately zero.

forecast.loc[

    forecast["Solar Radiation(W/m²)"] < 20,

    "Predicted PV Power(W)"

] = 0


# ============================================================
# 18. PREVENT NEGATIVE POWER
# ============================================================

forecast["Predicted PV Power(W)"] = (

    forecast["Predicted PV Power(W)"]
    .clip(lower=0)

)


# ============================================================
# 19. LOCATION INFORMATION
# ============================================================

print("\n========================================")

print(
    "LOCATION: TEJGAON, DHAKA, BANGLADESH"
)

print(
    "Latitude :",
    latitude
)

print(
    "Longitude:",
    longitude
)

print(
    "Timezone :",
    "Asia/Dhaka"
)

print("========================================")


# ============================================================
# 20. DISPLAY FORECAST RESULTS
# ============================================================

print("\n========================================")

print(
    "   24-HOUR WEATHER-BASED PV PREDICTION"
)

print("========================================")


print(

    forecast[
        [
            "Time",
            "Temperature(°C)",
            "Humidity(%)",
            "Precipitation(mm)",
            "Cloud Cover(%)",
            "Wind Speed(km/h)",
            "Solar Radiation(W/m²)",
            "Predicted PV Power(W)"
        ]
    ].to_string(index=False)

)


# ============================================================
# 21. SAVE FORECAST DATA AS CSV
# ============================================================

output_file = (
    "Tejgaon_24_Hour_PV_Forecast.csv"
)


forecast.to_csv(

    output_file,

    index=False
)


print("\n========================================")

print(
    "Forecast CSV saved successfully!"
)

print(
    "File:",
    output_file
)

print("========================================")


# ============================================================
# 22. CREATE PV POWER GRAPH
# ============================================================

plt.figure(
    figsize=(12, 6)
)


plt.plot(

    forecast["Time"],

    forecast["Predicted PV Power(W)"],

    marker="o",

    linewidth=2

)


plt.xlabel(
    "Time"
)


plt.ylabel(
    "Predicted PV Power (W)"
)


plt.title(

    "24-Hour Weather-Based PV Power Prediction\n"
    "Tejgaon, Dhaka, Bangladesh"

)


plt.xticks(
    rotation=45
)


plt.grid(
    True
)


plt.tight_layout()


# ============================================================
# 23. SAVE GRAPH
# ============================================================

graph_file = (
    "Tejgaon_24_Hour_PV_Prediction.png"
)


plt.savefig(

    graph_file,

    dpi=300,

    bbox_inches="tight"

)


print("\n========================================")

print(
    "PV prediction graph saved successfully!"
)

print(
    "File:",
    graph_file
)

print("========================================")


# ============================================================
# 24. DISPLAY GRAPH
# ============================================================

plt.show()


# ============================================================
# 25. FINAL STATUS
# ============================================================

print("\n========================================")
print("        PROCESS COMPLETED")
print("========================================")

print(
    "Location: Tejgaon, Dhaka"
)

print(
    "Weather Forecast: 24 Hours"
)

print(
    "ML Model: Random Forest"
)

print(
    "Training Data: January-May 2025"
)

print(
    "Output CSV:",
    output_file
)

print(
    "Output Graph:",
    graph_file
)

print("========================================")