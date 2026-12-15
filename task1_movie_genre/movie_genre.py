import re
import pandas as pd
import joblib
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

nltk.download("wordnet", quiet=True)
lemmatizer = WordNetLemmatizer()

# ---------------- 1. LOAD DATA ----------------
train = pd.read_csv("data/train_data.txt", sep=" ::: ", engine="python", quoting=3,
                    names=["ID", "TITLE", "GENRE", "DESCRIPTION"])
test = pd.read_csv("data/test_data.txt", sep=" ::: ", engine="python", quoting=3,
                   names=["ID", "TITLE", "DESCRIPTION"])
test_sol = pd.read_csv("data/test_data_solution.txt", sep=" ::: ", engine="python", quoting=3,
                       names=["ID", "TITLE", "GENRE", "DESCRIPTION"])

print("Raw shapes:", train.shape, test.shape)

# ---------------- 2. DATA CLEANING (table level) ----------------
print("\nMissing values in train:\n", train.isnull().sum())

# Remove rows with missing genre or description
train = train.dropna(subset=["GENRE", "DESCRIPTION"])

# Remove extra spaces and make genre names consistent
train["GENRE"] = train["GENRE"].str.strip().str.lower()
test_sol["GENRE"] = test_sol["GENRE"].str.strip().str.lower()

# Remove duplicate plots
before = len(train)
train = train.drop_duplicates(subset=["DESCRIPTION"])
print("Duplicates removed:", before - len(train))

# Fill missing values in test (rows must stay, so we can compare with the solution file)
test["TITLE"] = test["TITLE"].fillna("")
test["DESCRIPTION"] = test["DESCRIPTION"].fillna("")

# ---------------- 3. TEXT CLEANING ----------------
def clean(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)            # remove HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove links
    text = re.sub(r"[^a-z\s]", " ", text)          # remove punctuation and numbers
    words = [lemmatizer.lemmatize(w) for w in text.split() if len(w) > 2]  # lemmatize, drop tiny words
    return " ".join(words)

train["text"] = (train["TITLE"].fillna("") + " " + train["DESCRIPTION"]).apply(clean)
test["text"] = (test["TITLE"] + " " + test["DESCRIPTION"]).apply(clean)

# Remove training rows whose text became empty after cleaning
train = train[train["text"].str.strip() != ""]

print("\nClean train shape:", train.shape)
print(train["GENRE"].value_counts())

# ---------------- 4. TF-IDF ----------------
tfidf = TfidfVectorizer(stop_words="english", max_features=100000,
                        ngram_range=(1, 2), sublinear_tf=True, min_df=2)
X_full = tfidf.fit_transform(train["text"])
y_full = train["GENRE"]

# ---------------- 5. COMPARE MODELS (validation split) ----------------
X_tr, X_val, y_tr, y_val = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42, stratify=y_full)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    print(f"{name} validation accuracy: {accuracy_score(y_val, model.predict(X_val)):.4f}")

# ---------------- 6. TUNE LINEAR SVM (cross-validation on training data only) ----------------
grid = GridSearchCV(LinearSVC(), {"C": [0.1, 0.3, 0.5, 1]}, cv=3, n_jobs=-1)
grid.fit(X_full, y_full)
print("\nBest C:", grid.best_params_, "| CV accuracy:", round(grid.best_score_, 4))
best = grid.best_estimator_

# ---------------- 7. FINAL TEST ----------------
preds = best.predict(tfidf.transform(test["text"]))
print("\nTest accuracy:", accuracy_score(test_sol["GENRE"], preds))
print(classification_report(test_sol["GENRE"], preds, zero_division=0))

# ---------------- 8. SAVE AND PREDICT ----------------
joblib.dump(best, "model.pkl")
joblib.dump(tfidf, "tfidf.pkl")

def predict_genre(plot):
    return best.predict(tfidf.transform([clean(plot)]))[0]

print("Sample prediction:", predict_genre(
    "A detective investigates a series of brutal murders in a small town."))