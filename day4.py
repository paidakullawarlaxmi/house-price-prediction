import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("house.csv")

print(data)



X = data[["size"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully")

print("Slope:", model.coef_)

print("Intercept:", model.intercept_)

import matplotlib.pyplot as plt

bedrooms = [2,3,4,5]
price = [20,30,40,50]

plt.scatter(bedrooms, price)

plt.xlabel("Bedrooms")
plt.ylabel("Price")
plt.title("Bedrooms vs Price")

plt.show()


