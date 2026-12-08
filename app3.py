
import streamlit as st
import numpy as np
import joblib

# --------------------------------
# 1. Load trained model and scaler
# --------------------------------

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# --------------------------------
# 2. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Banknote Authentication",
    page_icon="💵",
    layout="centered"
)

# --------------------------------
# 3. Application Title
# --------------------------------

st.title("💵 Banknote Authentication System")

st.write(
    "This Machine Learning application uses "
    "the K-Nearest Neighbors (KNN) algorithm "
    "to identify genuine and forged banknotes."
)

st.divider()

# --------------------------------
# 4. Input Section
# --------------------------------

st.subheader("Enter Banknote Measurements")

col1, col2 = st.columns(2)

with col1:
    variance = st.number_input(
        "Variance",
        value=0.0,
        format="%.4f"
    )

    skewness = st.number_input(
        "Skewness",
        value=0.0,
        format="%.4f"
    )

with col2:
    curtosis = st.number_input(
        "Curtosis",
        value=0.0,
        format="%.4f"
    )

    entropy = st.number_input(
        "Entropy",
        value=0.0,
        format="%.4f"
    )

st.divider()

# --------------------------------
# 5. Prediction Button
# --------------------------------

if st.button("🔍 Predict Banknote", use_container_width=True):

    # Convert inputs into NumPy array
    input_data = np.array([[
        variance,
        skewness,
        curtosis,
        entropy
    ]])

    # Apply the saved scaler
    scaled_data = scaler.transform(input_data)

    # Predict using trained KNN model
    prediction = model.predict(scaled_data)

    # Display prediction
    st.subheader("Prediction Result")

    if prediction[0] == 0:

        st.success("✅ Genuine Banknote")

        st.write(
            "The model predicts that this banknote "
            "is Genuine."
        )

    else:

        st.error("⚠️ Forged Banknote")

        st.write(
            "The model predicts that this banknote "
            "is Forged."
        )

    # --------------------------------
    # 6. Prediction Confidence
    # --------------------------------

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(scaled_data)[0]

        st.subheader("Prediction Details")

        for class_label, probability in zip(
            model.classes_, probabilities
        ):

            label = (
                "Genuine"
                if class_label == 0
                else "Forged"
            )

            st.write(
                f"{label}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))

# --------------------------------
# 7. Footer
# --------------------------------

st.divider()

st.caption(
    "Developed using Python, Streamlit, "
    "Scikit-learn and KNN Classification."
)
