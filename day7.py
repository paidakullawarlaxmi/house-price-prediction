import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("house.csv")

# Features and Target
X = data[["size"]]
y = data["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

print("Model Trained Successfully")

# User Input
size = float(input("Enter House Size: "))

# Prediction
new_house = pd.DataFrame({"size": [size]})

prediction = model.predict(new_house)

print("Predicted House Price:", prediction[0], "Lakhs")