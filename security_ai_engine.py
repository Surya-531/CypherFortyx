# =========================
# AI-Driven Zero Trust Engine
# =========================

import joblib
from lime.lime_text import LimeTextExplainer

# -------------------------
# Load models & encoders
# -------------------------
phishing_model = joblib.load("phishing_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

login_model = joblib.load("login_anomaly_model.pkl")
enc_user = joblib.load("enc_user.pkl")
enc_location = joblib.load("enc_location.pkl")
enc_device = joblib.load("enc_device.pkl")

# -------------------------
# Phishing prediction
# -------------------------
def predict_email(text):
    X = tfidf_vectorizer.transform([text])
    probs = phishing_model.predict_proba(X)[0]
    label = "Phishing" if probs[1] > 0.5 else "Legitimate"
    return label, probs[1]

# -------------------------
# Explainable AI (LIME)
# -------------------------
def explain_email(text, num_features=8):
    explainer = LimeTextExplainer(
        class_names=["Legitimate", "Phishing"]
    )

    def predict_proba(texts):
        X = tfidf_vectorizer.transform(texts)
        return phishing_model.predict_proba(X)

    exp = explainer.explain_instance(
        text,
        predict_proba,
        num_features=num_features
    )

    return [
        {
            "word": str(word),
            "impact": float(weight),
            "direction": "phishing" if weight > 0 else "legitimate"
        }
        for word, weight in exp.as_list()
    ]

# -------------------------
# Login anomaly detection
# -------------------------
import pandas as pd

def detect_login(user_id, login_hour, location, device):
    user = enc_user.transform([user_id])[0]
    loc = enc_location.transform([location])[0]
    dev = enc_device.transform([device])[0]

    X = pd.DataFrame([{
        "user_id": user,
        "login_hour": login_hour,
        "location": loc,
        "device": dev
    }])

    return login_model.predict(X)[0]
  # -1 = anomaly, 1 = normal

# -------------------------
# Risk score
# -------------------------
def calculate_risk(phishing_prob, login_anomaly):
    risk = 0
    if phishing_prob > 0.7:
        risk += 50
    elif phishing_prob > 0.3:
        risk += 30
    if login_anomaly == -1:
        risk += 40
    return min(risk, 100)

# -------------------------
# Zero Trust decision
# -------------------------
def zero_trust_action(risk):
    if risk >= 70:
        return "BLOCK"
    elif risk >= 40:
        return "MFA"
    else:
        return "ALLOW"

# -------------------------
# Demo run
# -------------------------
if __name__ == "__main__":

    email = "Congratulations! Call now to claim your 150p prize."
    user_id = "U01"
    login_hour = 2
    location = "Remote"
    device = "Unknown"

    label, phishing_prob = predict_email(email)
    login_result = detect_login(user_id, login_hour, location, device)
    risk = calculate_risk(phishing_prob, login_result)
    action = zero_trust_action(risk)
    explanation = explain_email(email)

    print("Prediction:", label)
    print("Phishing Probability:", phishing_prob)
    print("Login Status:", "Anomaly" if login_result == -1 else "Normal")
    print("Risk Score:", risk)
    print("Zero Trust Action:", action)
    print("Explainable AI:", explanation)
