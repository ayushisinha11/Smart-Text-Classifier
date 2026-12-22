import pandas as pd

df = pd.read_csv("data/SMSSpamCollection", sep="\t",
                 names=["label", "message"], quoting=3)

print(df.shape)
print(df["label"].value_counts())
print(df.head(3))