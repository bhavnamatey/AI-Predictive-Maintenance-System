
import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model():
    return joblib.load(
        "models/predictive_maintenance_model.pkl"
    )

model = load_model()

st.title("Bulk Machine Failure Prediction")

st.write("Upload CSV or Excel file containing machine sensor readings.")

uploaded_file = st.file_uploader(
    "Upload Machine Data",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_excel(uploaded_file)

    st.subheader("Uploaded Machine Data")
    st.dataframe(data)

    required_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        st.error(f"Missing columns: {missing}")

    elif st.button("Predict All Machines"):

        predictions = model.predict(data[required_columns])
        probabilities = model.predict_proba(
            data[required_columns]
        )[:, 1]

        results = data.copy()

        results["Prediction"] = [
            "Failure" if p == 1 else "No Failure"
            for p in predictions
        ]

        results["Failure Probability (%)"] = (
            probabilities * 100
        ).round(2)

        st.subheader("Prediction Results")
        st.dataframe(results)

        st.download_button(
            "Download Prediction Results",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="machine_predictions.csv",
            mime="text/csv"
        )
