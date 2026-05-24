"""
train_model.py
--------------
Trains Logistic Regression, Decision Tree, and Random Forest.
Saves the best model and all metrics to disk.
Run: python train_model.py
"""

import os
import json
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")           # headless – no display needed
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

from preprocess import load_and_preprocess
from generate_data import *   # creates the CSV if missing


# ── 0. Make sure data exists ─────────────────────────────────────
os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)

if not os.path.exists("data/credit_data.csv"):
    import generate_data  # runs the generation code

# ── 1. Preprocess ────────────────────────────────────────────────
X_train, X_test, y_train, y_test, feature_cols, df = load_and_preprocess()

# ── 2. Define Models ─────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

# ── 3. Train & Evaluate ──────────────────────────────────────────
results = {}
best_name, best_auc = None, -1

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred),  4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score(y_test, y_pred),    4),
        "f1":        round(f1_score(y_test, y_pred),        4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba),  4),
    }
    results[name] = metrics
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v}")

    # Save each trained model
    safe = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{safe}.pkl")

    if metrics["roc_auc"] > best_auc:
        best_auc  = metrics["roc_auc"]
        best_name = name

# ── 4. Save best model reference & metrics ───────────────────────
joblib.dump(models[best_name], "models/best_model.pkl")
with open("models/results.json", "w") as f:
    json.dump({"results": results, "best_model": best_name}, f, indent=2)

print(f"\n✅ Best model: {best_name}  (ROC-AUC = {best_auc})")

# ── 5. Confusion Matrix Plot ─────────────────────────────────────
best_model = models[best_name]
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Bad Risk", "Good Risk"],
            yticklabels=["Bad Risk", "Good Risk"], ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix – {best_name}")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=120)
plt.close()

# ── 6. Feature Importance Plot (Random Forest) ───────────────────
rf = models["Random Forest"]
importances = rf.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(7, 4))
colors = sns.color_palette("Blues_d", len(feature_cols))
ax.bar(range(len(feature_cols)),
       importances[sorted_idx],
       color=[colors[i] for i in range(len(feature_cols))])
ax.set_xticks(range(len(feature_cols)))
ax.set_xticklabels([feature_cols[i] for i in sorted_idx], rotation=45, ha="right", fontsize=9)
ax.set_title("Feature Importances – Random Forest")
ax.set_ylabel("Importance")
plt.tight_layout()
plt.savefig("models/feature_importance.png", dpi=120)
plt.close()

# ── 7. Save EDA dataset for app ──────────────────────────────────
df.to_csv("data/processed_data.csv", index=False)
print("\n✅ All models, plots, and metrics saved successfully.")
