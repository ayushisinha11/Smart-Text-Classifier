import joblib

model = joblib.load("model.joblib")

# (message, expected label)
tests = [
    ("A wire is hanging loose near the lab door", "Safety"),
    ("How do I start learning machine learning?", "Learning"),
    ("My laptop battery drains very fast", "IT Support"),
    ("The library will close early on Friday", "General"),
    ("Please reset my account password", "IT Support"),        # similar-word pair
    ("Remember to lock the cupboard with your password sheet", "General"),  # similar-word pair
]

texts = [t for t, _ in tests]
preds = model.predict(texts)

correct = 0
for (text, expected), pred in zip(tests, preds):
    ok = pred == expected
    correct += ok
    print(f"{'OK ' if ok else 'ERR'} expected={expected:11} got={pred:11} <- {text}")
print(f"\n{correct}/{len(tests)} correct")