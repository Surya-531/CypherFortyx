# =========================
# Explainable AI (LIME)
# =========================

import joblib
from lime.lime_text import LimeTextExplainer

# -------------------------
# Load trained artifacts
# -------------------------
phishing_model = joblib.load("phishing_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

# -------------------------
# Prediction function for LIME
# -------------------------
def predict_proba(texts):
    vectors = tfidf_vectorizer.transform(texts)
    return phishing_model.predict_proba(vectors)

# -------------------------
# Generate explanation
# -------------------------
def explain_email(text, num_features=10):
    """
    Returns explainable AI output for a given email/message.
    """
    explainer = LimeTextExplainer(
        class_names=["Legitimate", "Phishing"]
    )

    explanation = explainer.explain_instance(
        text,
        predict_proba,
        num_features=num_features
    )

    # Convert explanation to JSON-ready format
    xai_output = [
        {
            "word": str(word),
            "impact": float(weight),
            "direction": "phishing" if weight > 0 else "legitimate"
        }
        for word, weight in explanation.as_list()
    ]

    return xai_output

# -------------------------
# Demo / Test Run
# -------------------------
if __name__ == "__main__":
    sample_text = "Congratulations! Call now to claim your 150p prize."

    explanation = explain_email(sample_text)

    print("Explainable AI Output:")
    for item in explanation:
        print(item)
