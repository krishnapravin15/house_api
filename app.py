import streamlit as st
import pandas as pd
import numpy as np

# -----------------------------
# Dummy dataset
# -----------------------------
data = {
    "area": [1000, 1500, 2000, 2500, 3000],
    "bedrooms": [2, 3, 3, 4, 4],
    "bathrooms": [1, 2, 2, 3, 3],
    "age": [10, 5, 8, 12, 6],
    "parking": [1, 1, 0, 1, 1],
    "price": [200000, 250000, 270000, 300000, 350000]
}
df = pd.DataFrame(data)

# -----------------------------
# Manual Linear Regression Using Normal Equation
# -----------------------------
X = df[["area", "bedrooms", "bathrooms", "age", "parking"]].values
y = df["price"].values.reshape(-1, 1)

# Add bias column
X_b = np.c_[np.ones((X.shape[0], 1)), X]

# θ = (XᵀX)^(-1) Xᵀy
theta = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🏠 House Price Prediction App (No sklearn)")

st.write("Enter the details below:")

area = st.number_input("Enter Area (in sq ft)", min_value=500, max_value=5000, step=100)
bedrooms = st.slider("Number of Bedrooms", 1, 10, 3)
bathrooms = st.slider("Number of Bathrooms", 1, 5, 2)
age = st.number_input("House Age (years)", min_value=1, max_value=50, step=1)
parking = st.selectbox("Parking Available?", ["Yes", "No"])
parking_val = 1 if parking == "Yes" else 0

if st.button("Predict Price"):
    # Prepare input with bias term
    new_features = np.array([[1, area, bedrooms, bathrooms, age, parking_val]])
    predicted_price = float(new_features.dot(theta))

    st.success(f"Estimated Price: 💰 {predicted_price:,.2f} INR")
