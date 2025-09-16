# ml_training/scripts/generate_realistic_data.py
import pandas as pd
import numpy as np

np.random.seed(42)

n_samples = 5000 # adjust as needed

# Generate features within realistic NE ranges
soil_ec = np.random.normal(loc=0.8, scale=0.3, size=n_samples)      # avg EC ~0.8
soil_ec = np.clip(soil_ec, 0.1, 1.5)  # keep within realistic range

soil_moisture = np.random.normal(loc=30, scale=8, size=n_samples)  # avg ~30%
soil_moisture = np.clip(soil_moisture, 10, 45)

temperature = np.random.normal(loc=25, scale=5, size=n_samples)    # avg ~25°C
temperature = np.clip(temperature, 10, 35)

humidity = np.random.normal(loc=80, scale=7, size=n_samples)       # avg ~80%
humidity = np.clip(humidity, 65, 95)

# Define watering rule (heuristic)
water = []
for i in range(n_samples):
    if soil_moisture[i] < 25 and humidity[i] < 85 and soil_ec[i] < 1.2:
        water.append(1)  # Need watering
    else:
        water.append(0)  # Don't water

# Create DataFrame
df = pd.DataFrame({
    "soil_ec": soil_ec,
    "soil_moisture": soil_moisture,
    "temperature": temperature,
    "humidity": humidity,
    "water": water
})

# Save dataset
df.to_csv("./Data/processed_data.csv", index=False)
print("✅ Realistic synthetic dataset generated and saved to processed_data.csv")
