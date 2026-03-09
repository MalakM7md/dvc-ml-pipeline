import pandas as pd
from sklearn.model_selection import train_test_split

# load dataset
df = pd.read_csv("data/iris.csv")

# split dataset
train, test = train_test_split(df, test_size=0.2, random_state=42)

# save files
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("Preprocessing complete")