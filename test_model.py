import pickle
import pandas as pd

# Load saved model
with open("house_model.pkl", "rb") as file:
    model = pickle.load(file)

# Predict
new_house = pd.DataFrame(
    {"size":[1800]}
)

prediction = model.predict(new_house)

print("Predicted Price:", prediction[0])