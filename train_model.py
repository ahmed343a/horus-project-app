"""
train_model.py
--------------
Generates a synthetic student dataset, trains Logistic Regression and a
Decision Tree, evaluates both, and saves everything into ./models.

Run:  python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
FEATURES = ["average_grade", "study_hours", "attendance_rate"]
CLASSES = ["At Risk", "Average", "Good", "Excellent"]


def generate_data(n: int = 3000, seed: int = SEED) -> pd.DataFrame:
    """Create a realistic synthetic dataset with noise."""
    rng = np.random.default_rng(seed)
    grade = np.clip(rng.normal(70, 15, n), 0, 100)
    hours = np.clip(rng.normal(15, 8, n), 0, 60)
    attendance = np.clip(rng.normal(82, 12, n), 0, 100)

    score = (
        0.50 * grade
        + 0.25 * (np.minimum(hours, 40) / 40 * 100)
        + 0.25 * attendance
        + rng.normal(0, 2.5, n)  # noise
    )
    labels = np.select(
        [score >= 80, score >= 68, score >= 55],
        ["Excellent", "Good", "Average"],
        default="At Risk",
    )
    return pd.DataFrame(
        {
            "average_grade": grade.round(1),
            "study_hours": hours.round(1),
            "attendance_rate": attendance.round(1),
            "performance": labels,
        }
    )


def evaluate(name, model, X_test, y_test, X, y):
    pred = model.predict(X_test)
    cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    return {
        "name": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "cv_mean": float(cv.mean()),
        "cv_std": float(cv.std()),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=CLASSES).tolist(),
        "report": classification_report(y_test, pred, labels=CLASSES, output_dict=True),
    }


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    df = generate_data()
    df.to_csv(MODELS_DIR / "dataset.csv", index=False)

    X, y = df[FEATURES], df["performance"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    logreg = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    ).fit(X_train, y_train)

    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [5, 10, 20]},
        cv=5,
        scoring="accuracy",
    ).fit(X_train, y_train)
    tree = grid.best_estimator_

    metrics = {
        "logistic": evaluate("Logistic Regression", logreg, X_test, y_test, X, y),
        "tree": evaluate("Decision Tree", tree, X_test, y_test, X, y),
        "tree_best_params": grid.best_params_,
        "classes": CLASSES,
        "features": FEATURES,
        "n_samples": len(df),
    }
    metrics["best_model"] = max(("logistic", "tree"), key=lambda k: metrics[k]["accuracy"])

    # Feature importance: tree importances + normalized |LR coefficients|
    coefs = np.abs(logreg.named_steps["clf"].coef_).mean(axis=0)
    metrics["importance"] = {
        "tree": dict(zip(FEATURES, tree.feature_importances_.tolist())),
        "logistic": dict(zip(FEATURES, (coefs / coefs.sum()).tolist())),
    }

    joblib.dump({"logistic": logreg, "tree": tree}, MODELS_DIR / "models.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Logistic Regression accuracy: {metrics['logistic']['accuracy']:.3f}")
    print(f"Decision Tree accuracy      : {metrics['tree']['accuracy']:.3f}")
    print(f"Best model: {metrics['best_model']}")


if __name__ == "__main__":
    main()
