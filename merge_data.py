import pandas as pd

a = pd.read_csv("data/part1.csv")
b = pd.read_csv("data/part2.csv")
data = pd.concat([a, b], ignore_index=True)
data.to_csv("data/data.csv", index=False)
print(data.shape)