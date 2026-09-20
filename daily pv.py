import pandas as pd
import matplotlib.pyplot as plt

# CSV data load
data = pd.read_csv("Combined_Solar_Field_Data_Jan_Jun_2025.csv")

# Irradiance vs Power graph
plt.scatter(data["Irradiance(W/m²)"], data["Power_Tracking(W)"])

plt.xlabel("Irradiance (W/m²)")
plt.ylabel("PV Power (W)")
plt.title("Irradiance vs PV Power")

plt.show()
# Convert Timestamp to date-time
data["Timestamp"] = pd.to_datetime(data["Timestamp"])

# Time vs Power graph
plt.figure(figsize=(12, 5))
plt.plot(data["Timestamp"], data["Power_Tracking(W)"])

plt.xlabel("Date and Time")
plt.ylabel("PV Power (W)")
plt.title("PV Power Variation with Time")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()
# Select one day
one_day = data[data["Date"] == "2025-01-15"]

# Plot power during that day
plt.figure(figsize=(10, 5))
plt.plot(one_day["Timestamp"], one_day["Power_Tracking(W)"], marker="o")

plt.xlabel("Time")
plt.ylabel("PV Power (W)")
plt.title("Daily PV Power Profile - 15 January 2025")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()