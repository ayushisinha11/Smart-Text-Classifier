import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from metrics import show_metrics

df = pd.read_csv("data/data.csv")   # columns: text, label

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2,
    random_state=42, stratify=df["label"])

model = make_pipeline(TfidfVectorizer(),
                        LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)


show_metrics(model, X_train, y_train, X_test, y_test)

joblib.dump(model, "model.joblib")