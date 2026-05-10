"""
Student Performance Prediction - Flask Web App
================================================
Run this AFTER training the model with train_model.py
Access at: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
import joblib
import json
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# ── Load model artifacts ──────────────────────
MODEL_PATH    = "models/best_model.pkl"
SCALER_PATH   = "models/scaler.pkl"
METADATA_PATH = "models/metadata.json"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "❌ Model not found! Please run: python train_model.py first."
    )

model    = joblib.load(MODEL_PATH)
scaler   = joblib.load(SCALER_PATH)
with open(METADATA_PATH) as f:
    metadata = json.load(f)

FEATURE_COLS = metadata["feature_cols"]


# ── Helper ────────────────────────────────────
GENDER_MAP    = {"Male": 0, "Female": 1}
SES_MAP       = {"Low": 0, "Medium": 1, "High": 2}
PARENT_ED_MAP = {"None": 0, "Primary": 1, "Secondary": 2, "Tertiary": 3}

def build_features(form):
    """Convert form/JSON input into model feature array."""
    return np.array([[
        int(form.get("age", 18)),
        GENDER_MAP.get(form.get("gender", "Male"), 0),
        float(form.get("study_hours", 3)),
        float(form.get("attendance", 75)),
        float(form.get("previous_grade", 60)),
        float(form.get("assignment_rate", 70)),
        int(form.get("participation", 5)),
        SES_MAP.get(form.get("ses", "Medium"), 1),
        int(form.get("internet", 1)),
        PARENT_ED_MAP.get(form.get("parent_edu", "Secondary"), 2),
        int(form.get("extracurricular", 0)),
        int(form.get("tutoring", 0)),
        int(form.get("absences", 5)),
    ]])


# ── Routes ────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", metadata=metadata)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() or request.form

        features     = build_features(data)
        features_scaled = scaler.transform(features)

        prediction   = model.predict(features_scaled)[0]
        probability  = model.predict_proba(features_scaled)[0]

        at_risk_prob = round(float(probability[1]) * 100, 1)
        safe_prob    = round(float(probability[0]) * 100, 1)

        # Risk level
        if at_risk_prob >= 70:
            risk_level = "High Risk"
            color      = "#ef4444"
            advice     = [
                "Schedule immediate one-on-one tutoring sessions",
                "Notify parents/guardians about academic performance",
                "Create a personalised academic improvement plan",
                "Increase attendance monitoring frequency",
                "Refer to school counsellor for additional support",
            ]
        elif at_risk_prob >= 40:
            risk_level = "Medium Risk"
            color      = "#f59e0b"
            advice     = [
                "Monitor student progress weekly",
                "Encourage participation in study groups",
                "Provide additional practice materials",
                "Check in with student regularly",
            ]
        else:
            risk_level = "Low Risk"
            color      = "#10b981"
            advice     = [
                "Student is performing well — keep encouraging",
                "Consider enrichment or advanced materials",
                "Celebrate achievements to maintain motivation",
            ]

        return jsonify({
            "success":      True,
            "prediction":   int(prediction),
            "at_risk":      bool(prediction == 1),
            "at_risk_prob": at_risk_prob,
            "safe_prob":    safe_prob,
            "risk_level":   risk_level,
            "color":        color,
            "advice":       advice,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/bulk_predict", methods=["POST"])
def bulk_predict():
    """Accept CSV upload, return predictions for all rows."""
    try:
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "No file uploaded"}), 400

        df = pd.read_csv(file)
        results = []

        for _, row in df.iterrows():
            features = build_features(row)
            features_scaled = scaler.transform(features)
            prob = model.predict_proba(features_scaled)[0][1]
            results.append({
                "student_id":   str(row.get("student_id", "N/A")),
                "at_risk_prob": round(float(prob) * 100, 1),
                "risk_level":   "High" if prob >= 0.7 else ("Medium" if prob >= 0.4 else "Low"),
            })

        at_risk_count = sum(1 for r in results if r["risk_level"] == "High")
        return jsonify({
            "success":       True,
            "total":         len(results),
            "at_risk_count": at_risk_count,
            "results":       results,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/model_info")
def model_info():
    return jsonify(metadata)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
