import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/SMSSpamCollection", sep="\t",
                 names=["label", "message"], quoting=3)

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2,
    random_state=42, stratify=df["label"])

model = make_pipeline(TfidfVectorizer(),
                      LogisticRegression(class_weight="balanced"))
model.fit(X_train, y_train)


from metrics import show_metrics
show_metrics(model, X_train, y_train, X_test, y_test)

joblib.dump(model, "model.joblib")