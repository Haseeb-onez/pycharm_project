"""
Titanic Survival Prediction - Model Training Script
Trains a Random Forest classifier and saves it + preprocessing artifacts.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, classification_report)

RANDOM_STATE = 42

# ---------- Load ----------
df = pd.read_csv("titanic.csv")

# ---------- Feature selection ----------
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
target = "survived"
data = df[features + [target]].copy()

# ---------- Preprocessing ----------
data["age"] = data["age"].fillna(data["age"].median())
data["embarked"] = data["embarked"].fillna(data["embarked"].mode()[0])
data["family_size"] = data["sibsp"] + data["parch"] + 1
data["is_alone"] = (data["family_size"] == 1).astype(int)

data["sex"] = data["sex"].map({"male": 0, "female": 1})
data["embarked"] = data["embarked"].map({"S": 0, "C": 1, "Q": 2})

X = data.drop(columns=[target])
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- Train / compare models ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=RANDOM_STATE),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    proba = model.predict_proba(X_test_scaled)[:, 1]
    results[name] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
        "cv_mean_acc": cross_val_score(model, X_train_scaled, y_train, cv=5).mean(),
    }

for name, m in results.items():
    print(f"\n{name}")
    for k, v in m.items():
        print(f"  {k}: {v:.4f}")

# ---------- Pick best model (Random Forest) ----------
best_model = models["Random Forest"]
print("\nClassification report (Random Forest):")
print(classification_report(y_test, best_model.predict(X_test_scaled)))
print("Confusion matrix:")
print(confusion_matrix(y_test, best_model.predict(X_test_scaled)))

# ---------- Save artifacts ----------
joblib.dump(best_model, "titanic_model.pkl")
joblib.dump(scaler, "titanic_scaler.pkl")
joblib.dump(list(X.columns), "titanic_features.pkl")
print("\nSaved: titanic_model.pkl, titanic_scaler.pkl, titanic_features.pkl")
