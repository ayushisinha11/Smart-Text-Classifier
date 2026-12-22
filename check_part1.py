import pandas as pd

df = pd.read_csv("data/part1.csv")
print(df["label"].value_counts())
print(df["text"].duplicated().sum())