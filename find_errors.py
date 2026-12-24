import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

model = joblib.load("model.joblib")
df = pd.read_csv("data/data.csv")

# Must match train.py exactly, otherwise you'll see messages the model trained on
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2,
    random_state=42, stratify=df["label"])

preds = model.predict(X_test)
wrong = preds != y_test

print(f"Wrong predictions: {wrong.sum()} out of {len(y_test)}\n")
for text, true, pred in zip(X_test[wrong], y_test[wrong], preds[wrong]):
    print(f"TEXT: {text}")
    print(f"TRUE: {true}   PRED: {pred}\n")