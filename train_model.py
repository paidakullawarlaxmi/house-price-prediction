import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = pd.read_csv("house.csv")

X = data[["size"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

with open("house_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")