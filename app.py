
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.pkl")

st.title("🚢 Titanic Passenger Survival Prediction")

# Input fields
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 600.0, 32.2)
embarked = st.selectbox("Embarked Port", ["C", "Q", "S"])

# Encoding
sex = 1 if sex == "male" else 0
embarked_map = {"C": 0, "Q": 1, "S": 2}
embarked = embarked_map[embarked]

# Feature vector
features = [[pclass, sex, age, sibsp, parch, fare, embarked]]

if st.button("Predict"):
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1] * 100
    st.write(f"**Survival Probability:** {probability:.2f}%")
    if prediction == 1:
        st.success("✅ Passenger likely survived!")
    else:
        st.error("❌ Passenger unlikely to survive.")
