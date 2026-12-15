"""Train and compare ML models that predict machine failure from sensor readings."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["air_temp", "process_temp", "rot_speed", "torque", "tool_wear"]


def make_data(n=6000, seed=42):
    """Simulated sensor data. Replace with a real dataset (e.g. NASA C-MAPSS) if available."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "air_temp": rng.normal(300, 2, n),          # Kelvin
        "process_temp": rng.normal(310, 1.5, n),    # Kelvin
        "rot_speed": rng.normal(1500, 150, n),      # rpm
        "torque": rng.normal(40, 10, n),            # Nm
        "tool_wear": rng.uniform(0, 250, n),        # minutes
    })
    # Failure risk rises with heat gap, torque and tool wear; falls with speed.
    heat_gap = df.process_temp - df.air_temp
    score = (-3.2 + 0.5 * (heat_gap - 10) + 0.05 * (df.torque - 40)
             + 0.02 * (df.tool_wear - 125) - 0.002 * (df.rot_speed - 1500))
    prob = 1 / (1 + np.exp(-score))
    df["failure"] = (rng.random(n) < prob).astype(int)
    return df


def main():
    df = make_data()
    df.to_csv("sensor_data.csv", index=False)
    X, y = df[FEATURES], df["failure"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, zero_division=0),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "ROC-AUC": roc_auc_score(y_te, proba),
        })
        fitted[name] = model

    results = pd.DataFrame(rows).round(3).sort_values("F1", ascending=False)
    results.to_csv("model_results.csv", index=False)
    best = results.iloc[0]["Model"]
    joblib.dump(fitted[best], "best_model.joblib")
    joblib.dump(fitted["Random Forest"], "rf_model.joblib")
    print(f"Failure rate in data: {y.mean():.1%}")
    print(results.to_string(index=False))
    print(f"\nBest model by F1: {best}")


if __name__ == "__main__":
    main()
