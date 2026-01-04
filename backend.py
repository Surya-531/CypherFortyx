from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from security_ai_engine import (
    predict_email,
    detect_login,
    calculate_risk,
    zero_trust_action
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):

    df = pd.read_csv(file.file)

    results = []
    phishing_count = 0
    anomaly_count = 0
    blocked_count = 0
    total_risk = 0

    for _, row in df.iterrows():

        email_text = row["email_text"] if "email_text" in row else row.iloc[0]

        # ML 1: Phishing
        label, phishing_prob = predict_email(email_text)

        # ML 2: Login anomaly (demo values)
        login_anomaly = detect_login(
            user_id="U01",
            login_hour=2,
            location="Remote",
            device="Unknown"
        )

        # Risk + Zero Trust
        risk = calculate_risk(phishing_prob, login_anomaly)
        action = zero_trust_action(risk)

        total_risk += risk

        if label == "Phishing":
            phishing_count += 1
        if action != "ALLOW":
            anomaly_count += 1
        if action == "BLOCK":
            blocked_count += 1

        results.append({
            "email_text": email_text,
            "prediction": label,
            "risk_score": risk,
            "action": action
        })

    return {
        "metrics": {
            "threats": len(results),
            "phishing": phishing_count,
            "anomaly": anomaly_count,
            "blocked": blocked_count,
            "risk_avg": round(total_risk / len(results), 2)
        },
        "results": results
    }
