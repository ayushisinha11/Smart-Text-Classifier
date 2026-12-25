import joblib

model = joblib.load("model.joblib")
vec, clf = model[0], model[1]
words = vec.get_feature_names_out()
classes = list(clf.classes_)

errors = [
    ("I want to learn Python from the beginning", "Learning", "General"),
    ("I got an electric shock from the switchboard", "Safety", "General"),
    ("There is a blood donation drive in the main hall on Wednesday", "General", "Safety"),
]

for text, true, pred in errors:
    x = vec.transform([text]).toarray()[0]
    push = (clf.coef_[classes.index(pred)] - clf.coef_[classes.index(true)]) * x
    print("\n" + text)
    for i in push.argsort()[::-1][:4]:
        if push[i] > 0:
            print("  pushed to", pred, ":", words[i], round(float(push[i]), 2))
    unseen = [w for w in vec.build_analyzer()(text) if w not in vec.vocabulary_]
    print("  never seen in training:", unseen)