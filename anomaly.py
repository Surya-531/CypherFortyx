# =========================
# Login Anomaly Detection
# Isolation Forest
# =========================

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv("login_logs.csv")

# -------------------------
# Encode categorical data
# -------------------------
enc_user = LabelEncoder()
enc_location = LabelEncoder()
enc_device = LabelEncoder()

df["user_id"] = enc_user.fit_transform(df["user_id"])
df["location"] = enc_location.fit_transform(df["location"])
df["device"] = enc_device.fit_transform(df["device"])

X = df[["user_id", "login_hour", "location", "device"]]

# -------------------------
# Train Isolation Forest
# -------------------------
model = IsolationForest(
    n_estimators=100,
    contamination=0.15,
    random_state=42
)

model.fit(X)

# -------------------------
# Save model + encoders
# -------------------------
joblib.dump(model, "login_anomaly_model.pkl")
joblib.dump(enc_user, "enc_user.pkl")
joblib.dump(enc_location, "enc_location.pkl")
joblib.dump(enc_device, "enc_device.pkl")

print("Login anomaly model saved successfully")

# -------------------------
# Demo prediction
# -------------------------
sample = X.iloc[[0]]
prediction = model.predict(sample)

print("Prediction:", "Anomaly" if prediction[0] == -1 else "Normal")
