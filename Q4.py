import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
num_samples = 600

temperature = np.random.uniform(8.0, 38.0, num_samples)  # Celsius
humidity = np.random.uniform(25.0, 98.0, num_samples)  # Percentage
wind_speed = np.random.uniform(2.0, 45.0, num_samples)  # km/h
pressure = np.random.uniform(990.0, 1030.0, num_samples)  # hPa
#assigning the weather conditions based on meteorological patterns with slight sensor noise
weather_labels = []
for temp, hum, wind, pres in zip(temperature, humidity, wind_speed, pressure):
    hum_noisy = hum + np.random.normal(0, 2.5)
    pres_noisy = pres + np.random.normal(0, 1.5)

    if hum_noisy > 72 and pres_noisy < 1009:
        weather_labels.append("Rainy")
    elif hum_noisy < 55 and pres_noisy > 1012 and temp > 20:
        weather_labels.append("Sunny")
    else:
        weather_labels.append("Cloudy")
#creating the Data frams
df = pd.DataFrame({
    "Temperature_C": np.round(temperature, 2),
    "Humidity_pct": np.round(humidity, 2),
    "Wind_Speed_kmh": np.round(wind_speed, 2),
    "Pressure_hPa": np.round(pressure, 2),
    "Weather_Condition": weather_labels,
})

print("Sample Dataset:")
print(df.head(), "\n")

X = df[["Temperature_C", "Humidity_pct", "Wind_Speed_kmh", "Pressure_hPa"]]
y = df["Weather_Condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
#Standardizing features so all variable are on the same scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
#initializing and training the logistic Regression classifier
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
#Predicting on the test Set to evaluate the performance
y_pred = model.predict(X_test_scaled)

print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
print(
    pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in model.classes_],
        columns=[f"Pred_{c}" for c in model.classes_],
    ),
    "\n",
)

print("Classification Report:")
print(classification_report(y_test, y_pred))
new_sample = pd.DataFrame(
    [[16.5, 86.0, 24.0, 998.5]],
    columns=["Temperature_C", "Humidity_pct", "Wind_Speed_kmh", "Pressure_hPa"],
)
new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)[0]
probabilities = model.predict_proba(new_sample_scaled)[0]

print("New Observation Prediction:")
print(f"Input: {new_sample.to_dict(orient='records')[0]}")
print(f"Predicted Weather: {prediction}")
for label, prob in zip(model.classes_, probabilities):
    print(f"  {label}: {prob * 100:.2f}%")