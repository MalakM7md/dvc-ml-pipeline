import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

test = pd.read_csv("data/test.csv")

X_test = test.drop("species", axis=1)
y_test = test["species"]

model = joblib.load("models/model.pkl")

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

metrics = {"accuracy": acc}

with open("metrics/metrics.json", "w") as f:
    json.dump(metrics, f)

cm = confusion_matrix(y_test, pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.savefig("plots/confusion_matrix.png")

print("Validation complete")