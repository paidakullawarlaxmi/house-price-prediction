import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load Dataset
data = pd.read_csv("house.csv")

# Features and Target
X = data[["size"]]
y = data["price"]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Title
st.title("🏠 House Price Predictor")

st.info("Enter a house size and click Predict")

# User Input
size = st.number_input(
    "Enter House Size",
    min_value=0.0,
    key="house_size"
)

# Predict Button
if st.button("Predict Price"):

    new_house = pd.DataFrame(
        {"size": [size]}
    )

    prediction = model.predict(new_house)

    st.success(
        f"Predicted House Price: ₹{prediction[0]:.2f} Lakhs"
    )

# Dataset Table
st.subheader("📋 House Dataset")
st.dataframe(data)

# Graph
st.subheader("📈 House Price Trend")
st.line_chart(data.set_index("size"))