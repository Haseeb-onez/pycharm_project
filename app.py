"""
Titanic Survival Prediction - Streamlit App
Run locally with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("titanic_model.pkl")
    scaler = joblib.load("titanic_scaler.pkl")
    feature_order = joblib.load("titanic_features.pkl")
    return model, scaler, feature_order

model, scaler, feature_order = load_artifacts()

st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter a passenger's details below to predict whether they would have "
    "survived the Titanic disaster. This app is powered by a Random Forest "
    "classifier trained on the classic Titanic dataset."
)

with st.form("passenger_form"):
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2,
                               help="1 = 1st (Upper), 2 = 2nd (Middle), 3 = 3rd (Lower)")
        sex = st.selectbox("Sex", ["male", "female"])
        age = st.slider("Age", 0, 80, 29)
        embarked = st.selectbox("Port of Embarkation", ["Southampton", "Cherbourg", "Queenstown"])

    with col2:
        sibsp = st.number_input("Siblings / Spouses Aboard", 0, 8, 0)
        parch = st.number_input("Parents / Children Aboard", 0, 6, 0)
        fare = st.number_input("Fare Paid (£)", 0.0, 600.0, 32.0, step=1.0)

    submitted = st.form_submit_button("Predict Survival")

if submitted:
    embark_map = {"Southampton": 0, "Cherbourg": 1, "Queenstown": 2}
    sex_map = {"male": 0, "female": 1}

    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0

    input_dict = {
        "pclass": pclass,
        "sex": sex_map[sex],
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked": embark_map[embarked],
        "family_size": family_size,
        "is_alone": is_alone,
    }

    input_df = pd.DataFrame([input_dict])[feature_order]
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()
    if prediction == 1:
        st.success(f"✅ **Predicted: Survived** — estimated survival probability: {probability:.1%}")
    else:
        st.error(f"❌ **Predicted: Did not survive** — estimated survival probability: {probability:.1%}")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "Prediction is based on a machine learning model trained on historical Titanic "
        "passenger data and reflects statistical patterns only — not a comment on any real individual."
    )

st.divider()
st.caption("Built as part of the NAVTTC Hunarmand Pakistan AI/ML course — Assignment 7 Capstone Project.")
