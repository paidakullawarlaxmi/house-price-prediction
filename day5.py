import pandas as pd

data = pd.read_csv("house.csv")

print(data)

import pandas as pd




#

data = pd.read_csv("house.csv")

X = data[["size"]]

y = data["price"]

print("Features:")
print(X)

print("\nTarget:")
print(y)







from sklearn.model_selection import train_test_split
import pandas as pd

data = pd.read_csv("house.csv")

X = data[["size"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Data")
print(X_train)

print("\nTesting Data")
print(X_test)







from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully")

import pandas as pd

new_house = pd.DataFrame({"size":[1800]})

prediction = model.predict(new_house)

print("Predicted Price:", prediction[0])