import joblib
from flask import Flask, render_template, request

app = Flask(__name__)
model = joblib.load("model.joblib")

@app.route("/", methods=["GET", "POST"])
def home():
    text, label, chance = "", None, None
    if request.method == "POST":
        text = request.form["message"]
        if text.strip():
            label = model.predict([text])[0]
            chance = round(model.predict_proba([text])[0][1] * 100)
    return render_template("index.html", text=text, label=label, chance=chance)

app.run(debug=True)