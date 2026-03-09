import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("data/train.csv")

X = train.drop("species", axis=1)
y = train["species"]

model = LogisticRegression(max_iter=200)

model.fit(X, y)

joblib.dump(model, "models/model.pkl")

print("Model trained")