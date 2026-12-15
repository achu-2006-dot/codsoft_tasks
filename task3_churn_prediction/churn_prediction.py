import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, f1_score)

# ---------------- 1. LOAD AND INSPECT ----------------
df = pd.read_csv("data/Churn_Modelling.csv")
print("Raw shape:", df.shape)
print("Missing values per column:\n", df.isnull().sum())
print("Full-row duplicates:", df.duplicated().sum())
print("Duplicate CustomerIds:", df["CustomerId"].duplicated().sum())
print(df["Exited"].value_counts())

# ---------------- 2. DATA CLEANING ----------------
df = df.drop_duplicates()
df = df.dropna()
df["Geography"] = df["Geography"].str.strip()
df["Gender"] = df["Gender"].str.strip()

# Sanity checks on values
print("\nAge range:", df["Age"].min(), "-", df["Age"].max())
print("CreditScore range:", df["CreditScore"].min(), "-", df["CreditScore"].max())
df = df[(df["Age"] >= 18) & (df["CreditScore"] > 0)]

# Identifier columns are not useful for prediction
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# ---------------- 3. FEATURE ENGINEERING ----------------
df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
df["TenureByAge"] = df["Tenure"] / df["Age"]
df["IsZeroBalance"] = (df["Balance"] == 0).astype(int)
df["ProductsPerTenure"] = df["NumOfProducts"] / (df["Tenure"] + 1)

df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

X = df.drop(columns=["Exited"]).astype(float)
y = df["Exited"]

# ---------------- 4. SPLIT (before any fitting, to avoid leakage) ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------- 5. OUTLIER HANDLING (bounds from training data only) ----------------
for col in ["CreditScore", "Age", "BalanceSalaryRatio"]:
    q1, q3 = X_train[col].quantile(0.25), X_train[col].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    X_train[col] = X_train[col].clip(low, high)
    X_test[col] = X_test[col].clip(low, high)

# ---------------- 6. SCALING (for Logistic Regression) ----------------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------- 7. EVALUATION HELPER ----------------
results = []

def evaluate(name, y_true, preds, proba):
    cm = confusion_matrix(y_true, preds)
    acc = accuracy_score(y_true, preds)
    auc = roc_auc_score(y_true, proba)
    print(f"\n===== {name} =====")
    print("Accuracy:", round(acc, 4))
    print("ROC-AUC:", round(auc, 4))
    print(cm)
    print(classification_report(y_true, preds, digits=4))
    results.append((name, acc, auc, f1_score(y_true, preds)))

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Churned"],
                yticklabels=["Stayed", "Churned"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png", dpi=150)
    plt.close()

# ---------------- 8. MODELS ----------------
# Logistic Regression
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X_train_s, y_train)
evaluate("Logistic Regression", y_test, lr.predict(X_test_s), lr.predict_proba(X_test_s)[:, 1])

# Random Forest
rf = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3,
                            class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
evaluate("Random Forest", y_test, rf.predict(X_test), rf.predict_proba(X_test)[:, 1])

# Gradient Boosting tuned with cross-validation on the training data only
param_grid = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "subsample": [0.8, 1.0],
}
grid = GridSearchCV(GradientBoostingClassifier(random_state=42),
                    param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
grid.fit(X_train, y_train)
print("\nBest Gradient Boosting params:", grid.best_params_)
gb = grid.best_estimator_
evaluate("Gradient Boosting (tuned)", y_test, gb.predict(X_test), gb.predict_proba(X_test)[:, 1])

# ---------------- 9. THRESHOLD TUNING (chosen on training data only) ----------------
cv_proba = cross_val_predict(gb, X_train, y_train, cv=5, method="predict_proba")[:, 1]
thresholds = np.arange(0.1, 0.9, 0.02)
best_t = max(thresholds, key=lambda t: f1_score(y_train, (cv_proba >= t).astype(int)))
print("\nBest threshold for F1 (from cross-validation):", round(best_t, 2))

test_proba = gb.predict_proba(X_test)[:, 1]
evaluate("Gradient Boosting (tuned threshold)", y_test,
         (test_proba >= best_t).astype(int), test_proba)

# ---------------- 10. SUMMARY AND FEATURE IMPORTANCE ----------------
print("\n===== SUMMARY =====")
print(pd.DataFrame(results, columns=["Model", "Accuracy", "ROC-AUC", "F1 (churn)"]).round(4).to_string(index=False))

importance = pd.Series(gb.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance (Gradient Boosting):")
print(importance.round(4))