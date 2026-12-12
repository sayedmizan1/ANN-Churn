
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf

# ---------------------------------
# Load trained model and encoders
# ---------------------------------

model = tf.keras.models.load_model("model.h5")

with open("label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open("onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


# ---------------------------------
# Streamlit Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write("Enter customer details below to predict the likelihood of customer churn.")

st.divider()


# ---------------------------------
# Customer Input Fields
# ---------------------------------

st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=600
    )

    geography = st.selectbox(
        "Geography",
        onehot_encoder_geo.categories_[0].tolist()
    )

    gender = st.selectbox(
        "Gender",
        label_encoder_gender.classes_.tolist()
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40
    )

    tenure = st.number_input(
        "Tenure (Years)",
        min_value=0,
        max_value=10,
        value=3
    )

with col2:
    balance = st.number_input(
        "Account Balance",
        min_value=0.0,
        value=60000.0
    )

    num_products = st.selectbox(
        "Number of Products",
        [1, 2, 3, 4],
        index=1
    )

    has_credit_card = st.selectbox(
        "Has Credit Card?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    is_active_member = st.selectbox(
        "Is Active Member?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=50000.0
    )


st.divider()


# ---------------------------------
# Prediction Button
# ---------------------------------

if st.button("Predict Customer Churn", type="primary"):

    # Step 1: Gender encoding
    gender_encoded = label_encoder_gender.transform([gender])[0]

    # Step 2: Geography one-hot encoding
    geo_encoded = onehot_encoder_geo.transform(
        [[geography]]
    ).toarray()

    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=onehot_encoder_geo.get_feature_names_out(
            ["Geography"]
        )
    )

    # Step 3: Prepare input DataFrame
    input_df = pd.DataFrame([[
        credit_score,
        gender_encoded,
        age,
        tenure,
        balance,
        num_products,
        has_credit_card,
        is_active_member,
        estimated_salary
    ]], columns=[
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary"
    ])

    # Step 4: Add Geography columns
    input_df = pd.concat(
        [input_df, geo_encoded_df],
        axis=1
    )

    # Step 5: Ensure feature order matches training data
    feature_columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "Geography_France",
        "Geography_Germany",
        "Geography_Spain"
    ]

    input_df = input_df[feature_columns]

    # Step 6: Apply fitted StandardScaler
    input_scaled = scaler.transform(input_df)

    # Step 7: ANN prediction
    prediction_probability = model.predict(
        input_scaled,
        verbose=0
    )[0][0]

    # Step 8: Display result
    st.subheader("Prediction Result")

    if prediction_probability >= 0.5:
        st.error("Customer is likely to LEAVE (Churn)")
    else:
        st.success("Customer is likely to STAY")

    st.metric(
        label="Churn Probability",
        value=f"{prediction_probability * 100:.2f}%"
    )

    st.progress(float(prediction_probability))
