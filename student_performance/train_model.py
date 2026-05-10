"""
Student Performance Prediction Model
=====================================
Final Year Project - Machine Learning Pipeline
Trains multiple ML models and saves the best one.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score
)
import joblib
import json
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC DATASET
# ─────────────────────────────────────────────
def generate_dataset(n_samples=1000, save_path="data/students.csv"):
    """
    Generates a realistic synthetic student dataset.
    Replace with your real CSV data if available.
    """
    np.random.seed(42)

    data = {
        "student_id":         range(1, n_samples + 1),
        "age":                np.random.randint(15, 22, n_samples),
        "gender":             np.random.choice(["Male", "Female"], n_samples),
        "study_hours_per_day":np.round(np.random.uniform(0.5, 8, n_samples), 1),
        "attendance_rate":    np.round(np.random.uniform(40, 100, n_samples), 1),
        "previous_grade":     np.round(np.random.uniform(30, 100, n_samples), 1),
        "assignments_completed": np.random.randint(0, 20, n_samples),
        "total_assignments":  [20] * n_samples,
        "participation_score":np.random.randint(1, 11, n_samples),
        "socioeconomic_status":np.random.choice(["Low", "Medium", "High"], n_samples),
        "internet_access":    np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        "parental_education": np.random.choice(
            ["None", "Primary", "Secondary", "Tertiary"], n_samples
        ),
        "extracurricular":    np.random.choice([0, 1], n_samples),
        "tutoring":           np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
        "absences":           np.random.randint(0, 30, n_samples),
    }

    df = pd.DataFrame(data)
    df["assignment_rate"] = (
        df["assignments_completed"] / df["total_assignments"] * 100
    ).round(1)

    # Derive final grade using weighted formula (realistic simulation)
    df["final_grade"] = (
        0.30 * df["previous_grade"]
        + 0.20 * df["study_hours_per_day"] * 10
        + 0.20 * df["attendance_rate"]
        + 0.10 * df["assignment_rate"]
        + 0.10 * df["participation_score"] * 10
        - 0.10 * df["absences"]
        + np.random.normal(0, 5, n_samples)
    ).clip(0, 100).round(1)

    # Risk label: At Risk if final grade < 50
    df["at_risk"] = (df["final_grade"] < 50).astype(int)
    df["performance_label"] = pd.cut(
        df["final_grade"],
        bins=[0, 49, 59, 69, 79, 100],
        labels=["Fail", "Pass", "Credit", "Merit", "Distinction"]
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"✅ Dataset saved to {save_path} ({n_samples} records)")
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    """Encode categoricals, scale numerics, return X, y."""
    df = df.copy()

    # Encode categorical columns
    le = LabelEncoder()
    cat_cols = ["gender", "socioeconomic_status", "parental_education"]
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    feature_cols = [
        "age", "gender", "study_hours_per_day", "attendance_rate",
        "previous_grade", "assignment_rate", "participation_score",
        "socioeconomic_status", "internet_access", "parental_education",
        "extracurricular", "tutoring", "absences"
    ]

    X = df[feature_cols]
    y = df["at_risk"]   # Binary: 1 = At Risk, 0 = Not At Risk

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

    return X_scaled, y, scaler, feature_cols


# ─────────────────────────────────────────────
# 3. TRAIN & EVALUATE MODELS
# ─────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train multiple classifiers, return results dict."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    best_model = None
    best_score = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc   = accuracy_score(y_test, y_pred)
        auc   = roc_auc_score(y_test, y_prob)
        cv    = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()
        report = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "model":    model,
            "accuracy": round(acc * 100, 2),
            "auc":      round(auc, 4),
            "cv_score": round(cv * 100, 2),
            "report":   report,
        }

        print(f"\n📊 {name}")
        print(f"   Accuracy : {acc*100:.2f}%")
        print(f"   AUC-ROC  : {auc:.4f}")
        print(f"   CV Score : {cv*100:.2f}%")

        if acc > best_score:
            best_score = acc
            best_model = (name, model)

    print(f"\n🏆 Best Model: {best_model[0]} ({best_score*100:.2f}%)")
    return results, best_model


# ─────────────────────────────────────────────
# 4. SAVE ARTIFACTS
# ─────────────────────────────────────────────
def save_artifacts(best_model_name, best_model, scaler, feature_cols, results):
    os.makedirs("models", exist_ok=True)

    # Save model & scaler
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler,     "models/scaler.pkl")

    # Save metadata
    meta = {
        "best_model_name": best_model_name,
        "feature_cols":    feature_cols,
        "model_scores": {
            name: {
                "accuracy": r["accuracy"],
                "auc":      r["auc"],
                "cv_score": r["cv_score"]
            }
            for name, r in results.items()
        }
    }

    with open("models/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n✅ Model artifacts saved to /models/")


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Student Performance ML Pipeline")
    print("=" * 50)

    # Step 1: Load or generate data
    df = generate_dataset(n_samples=1200)

    # Step 2: Preprocess
    X, y, scaler, feature_cols = preprocess(df)

    # Step 3: Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📁 Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"⚠️  At-Risk Students in dataset: {y.sum()} / {len(y)}")

    # Step 4: Train
    results, (best_name, best_model) = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    # Step 5: Feature importance (Random Forest / GB)
    if hasattr(best_model, "feature_importances_"):
        importances = dict(zip(feature_cols, best_model.feature_importances_))
        importances = dict(sorted(importances.items(), key=lambda x: -x[1]))
        print("\n🔍 Top Feature Importances:")
        for feat, imp in list(importances.items())[:5]:
            print(f"   {feat}: {imp:.4f}")

    # Step 6: Save
    save_artifacts(best_name, best_model, scaler, feature_cols, results)
    print("\n🎉 Training complete! Run app.py to launch the dashboard.\n")
