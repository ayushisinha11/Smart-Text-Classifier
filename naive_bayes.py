import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/data.csv")

# Same split as train.py, so the two models are compared on the same test messages
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2,
    random_state=42, stratify=df["label"])

# Naive Bayes pipeline: same vectorizer, different classifier
nb = make_pipeline(TfidfVectorizer(), MultinomialNB())
nb.fit(X_train, y_train)

lr = joblib.load("model.joblib")             # your Logistic Regression model

nb_preds = nb.predict(X_test)
lr_preds = lr.predict(X_test)

print("NB test accuracy:", nb.score(X_test, y_test))
print("LR test accuracy:", lr.score(X_test, y_test))

# Messages where the two models disagree
for text, true, a, b in zip(X_test, y_test, lr_preds, nb_preds):
    if a != b:
        print(f"TRUE: {true}  LR: {a}  NB: {b}  <- {text}")

joblib.dump(nb, "model_nb.joblib")