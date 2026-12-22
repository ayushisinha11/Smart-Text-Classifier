import joblib

model = joblib.load("model.joblib")

while True:
    text = input("Type a message (or q to quit): ")
    if text == "q":
        break
    label = model.predict([text])[0]
    chance = model.predict_proba([text])[0][1]
    print(label, "| spam chance:", round(chance * 100), "%")