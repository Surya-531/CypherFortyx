# =========================
# Phishing Detection Module
# =========================

import joblib

# -------------------------
# Load trained artifacts
# -------------------------
phishing_model = joblib.load("phishing_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")


# -------------------------
# Predict email phishing
# -------------------------
def predict_email(text: str):
    """
    Predict whether an email/message is phishing or legitimate.

    Returns:
        label (str): "Phishing" or "Legitimate"
        confidence (dict): probability scores
    """
    X = tfidf_vectorizer.transform([text])
    probs = phishing_model.predict_proba(X)[0]

    result = "Phishing" if probs[1] > 0.5 else "Legitimate"

    return result, {
        "legitimate": float(probs[0]),
        "phishing": float(probs[1])
    }


# -------------------------
# Risk score (0–100)
# -------------------------
def risk_score(confidence: dict):
    """
    Convert phishing probability into a risk score.
    """
    return int(confidence["phishing"] * 100)


# -------------------------
# Zero Trust action
# -------------------------
def zero_trust_action(score: int):
    """
    Decide action based on risk score.
    """
    if score >= 70:
        return "BLOCK"
    elif score >= 40:
        return "MFA"
    else:
        return "ALLOW"


# -------------------------
# Demo / Test Run
# -------------------------
if __name__ == "__main__":

    import pandas as pd

    # Load full dataset
    df = pd.read_csv("email_logs.csv")

    results = []

    for idx, row in df.iterrows():
        text = row["email_text"]

        label, confidence = predict_email(text)
        score = risk_score(confidence)
        action = zero_trust_action(score)

        results.append({
            "email_text": text,
            "prediction": label,
            "legitimate_prob": confidence["legitimate"],
            "phishing_prob": confidence["phishing"],
            "risk_score": score,
            "zero_trust_action": action
        })

    # Convert to DataFrame
    result_df = pd.DataFrame(results)

    # Save predictions
    result_df.to_csv("email_predictions.csv", index=False)

    print("✅ Prediction completed")
    print("📄 Output saved as email_predictions.csv")
