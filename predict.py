import joblib

model = joblib.load("model.joblib")

while True:
    text = input("Type a message (or q to quit): ").strip()
    if text.lower() == "q":
        break
    if not text:
        print("Please type something.")
        continue
    print("Label:", model.predict([text])[0])