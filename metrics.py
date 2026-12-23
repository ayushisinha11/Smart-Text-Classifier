from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)

def show_metrics(model, X_train, y_train, X_test, y_test):
    for name, X, y in [("TRAINING", X_train, y_train),
                       ("TEST", X_test, y_test)]:
        pred = model.predict(X)
        print("\n---", name, "---")
        print("Accuracy:", accuracy_score(y, pred))
        print(model.classes_)
        print(confusion_matrix(y, pred, labels=model.classes_))
        print(classification_report(y, pred))