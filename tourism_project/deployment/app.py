import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI
st.title("Wellness Tourism Package Prediction")
st.write("""
This application predicts whether a customer is likely to **purchase the Wellness Tourism Package**
based on their demographic details and sales interaction history.
Please enter the customer details below to get a prediction.
""")

# Categorical inputs (matching cleaned values from prep.py)
typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
gender = st.selectbox("Gender", ["Male", "Female"])
product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

# Numerical inputs
age = st.number_input("Age", min_value=18, max_value=90, value=35, step=1)
city_tier = st.selectbox("City Tier", [1, 2, 3])
duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1.0, max_value=120.0, value=15.0, step=1.0)
persons_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3, step=1)
followups = st.number_input("Number of Followups", min_value=1.0, max_value=10.0, value=3.0, step=1.0)
property_star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
num_trips = st.number_input("Number of Trips per Year", min_value=1.0, max_value=30.0, value=3.0, step=1.0)
passport = st.selectbox("Has Passport? (0 = No, 1 = Yes)", [0, 1])
pitch_score = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5])
own_car = st.selectbox("Owns a Car? (0 = No, 1 = Yes)", [0, 1])
children_visiting = st.number_input("Number of Children Visiting", min_value=0.0, max_value=5.0, value=1.0, step=1.0)
monthly_income = st.number_input("Monthly Income", min_value=1000.0, max_value=200000.0, value=22000.0, step=500.0)

# Assemble input into DataFrame with exact training column names
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": typeof_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": persons_visiting,
    "NumberOfFollowups": followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": children_visiting,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

# Predict button
if st.button("Predict Package Purchase"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"**Likely to Purchase** (Estimated Probability: **{probability:.1%}**)")
    else:
        st.warning(f"**Unlikely to Purchase** (Estimated Probability: **{probability:.1%}**)")
