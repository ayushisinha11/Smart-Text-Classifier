import pandas as pd

data = pd.read_csv("data/data.csv")
print(data["label"].value_counts())
print(data["text"].str.lower().str.strip().duplicated().sum())
print(data.isna().sum())