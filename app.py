import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Page Configuration
st.set_page_config(
    page_title="Medical Insurance Predictor",
    page_icon="🏥",
    layout="centered"
)

# 2. Load the Model
# We use st.cache_resource so the model stays in memory and doesn't reload on every click
@st.cache_resource
def load_model():
    return joblib.load('medical_insurance_model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()

# 3. App Title & Header
st.title("🏥 Medical Insurance Cost Predictor")
st.markdown("""
Estimate annual medical insurance charges based on demographic and health factors.
*Built with Gradient Boosting Regressor.*
""")

# 4. User Input Section (Sidebar)
st.sidebar.header("Patient Information")

def get_user_inputs():
    age = st.sidebar.slider("Age", 18, 100, 30)
    sex = st.sidebar.selectbox("Sex", ("female", "male"))
    bmi = st.sidebar.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0)
    children = st.sidebar.selectbox("Number of Children", (0, 1, 2, 3, 4, 5))
    smoker = st.sidebar.selectbox("Smoker?", ("yes", "no"))
    region = st.sidebar.selectbox("Region", ("southwest", "southeast", "northwest", "northeast"))

    # Mapping inputs to match the numerical training data
    # (Ensure these match the LabelEncoding you used on Kaggle)
    sex_map = {"female": 0, "male": 1}
    smoker_map = {"no": 0, "yes": 1}
    region_map = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}

    data = {
        'age': age,
        'sex': sex_map[sex],
        'bmi': bmi,
        'children': int(children),
        'smoker': smoker_map[smoker],
        'region': region_map[region]
    }
    return pd.DataFrame(data, index=[0])

input_df = get_user_inputs()

# 5. Display Input Data
st.subheader("Selected Profile")
st.dataframe(input_df)

# 6. Prediction Logic
if st.button("Calculate Prediction"):
    # Perform prediction
    prediction = model.predict(input_df)
    
    # Display Result
    st.success(f"### Estimated Annual Charges: **${prediction[0]:,.2f}**")
    
    # Contextual Insights
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        if input_df['smoker'][0] == 1:
            st.warning("🚨 **Smoking Status:** High impact on cost.")
        else:
            st.info("✅ **Non-smoker:** Beneficial for lower premiums.")
            
    with col2:
        if input_df['bmi'][0] >= 30:
            st.warning("⚠️ **High BMI:** Values over 30 generally increase charges.")
        else:
            st.info("📊 **BMI:** Within standard range.")

# 7. Footer
st.markdown("---")
st.caption("Note: This app is for educational purposes and project demonstration.")