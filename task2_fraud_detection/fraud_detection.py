import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")   # saves images without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 1. Load data
train = pd.read_csv("data/fraudTrain.csv")
test = pd.read_csv("data/fraudTest.csv")
train = train.sample(300000, random_state=42)  # faster training
print(train.shape, test.shape)
print(train["is_fraud"].value_counts())

# 2. Feature engineering
def prepare(df):
    df = df.copy()
    t = pd.to_datetime(df["trans_date_trans_time"])
    df["hour"] = t.dt.hour
    df["age"] = (t - pd.to_datetime(df["dob"])).dt.days // 365
    df["distance"] = np.sqrt((df["lat"] - df["merch_lat"])**2 +
                             (df["long"] - df["merch_long"])**2)
    df["gender"] = (df["gender"] == "M").astype(int)
    df = pd.get_dummies(df, columns=["category"])
    cols = ["amt", "gender", "city_pop", "hour", "age", "distance"] + \
           [c for c in df.columns if c.startswith("category_")]
    return df[cols].astype(float), df["is_fraud"]

X_train, y_train = prepare(train)
X_test, y_test = prepare(test)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 3. Scale (needed for Logistic Regression)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 4. Models
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
    "Decision Tree": (DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42), False),
    "Random Forest": (RandomForestClassifier(n_estimators=50, max_depth=15, class_weight="balanced",
                                             n_jobs=-1, random_state=42), False),
}

# 5. Train, evaluate, and save confusion matrix heatmaps
for name, (model, needs_scaling) in models.items():
    Xtr, Xte = (X_train_s, X_test_s) if needs_scaling else (X_train, X_test)
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    cm = confusion_matrix(y_test, preds)
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))

    print(f"\n===== {name} =====")
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
    print(cm)
    print(classification_report(y_test, preds, digits=4))

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{name.replace(' ', '_')}.png", dpi=150)
    plt.close()