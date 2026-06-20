import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("house.csv")

# Feature and Target
X = data[["size"]]
y = data["price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Dataset information
print("Total Rows:", len(data))
print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# Prediction
predictions = model.predict(X_test)

print("\nPredicted Values:")
print(predictions)

print("\nActual Values:")
print(y_test.values)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
print("\nMAE:", mae)

if len(y_test) > 1:
    r2 = r2_score(y_test, predictions)
    print("R2 Score:", r2)
else:
    print("R2 Score: Cannot calculate (need at least 2 test samples)")