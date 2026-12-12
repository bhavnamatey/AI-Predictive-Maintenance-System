
import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model():
    return joblib.load(
        "models/predictive_maintenance_model.pkl"
    )

model = load_model()

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ AI-Based Predictive Maintenance System")
st.write("Predict machine failure using AI and sensor data.")

tab1, tab2 = st.tabs([
    "🔧 Single Machine Prediction",
    "📁 Bulk Machine Prediction"
])

# ---------------------------------
# TAB 1: SINGLE MACHINE
# ---------------------------------

with tab1:

    st.header("Single Machine Prediction")
    st.write("Enter sensor readings for one machine.")

    col1, col2 = st.columns(2)

    with col1:
        machine_type = st.selectbox(
            "Machine Type", ["L", "M", "H"],
            key="single_type"
        )

        air_temp = st.number_input(
            "Air Temperature [K]",
            min_value=290.0, max_value=310.0,
            value=300.0, key="single_air"
        )

        process_temp = st.number_input(
            "Process Temperature [K]",
            min_value=300.0, max_value=320.0,
            value=310.0, key="single_process"
        )

    with col2:
        speed = st.number_input(
            "Rotational Speed [rpm]",
            min_value=1000, max_value=3000,
            value=1500, key="single_speed"
        )

        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0, max_value=100.0,
            value=40.0, key="single_torque"
        )

        wear = st.number_input(
            "Tool Wear [min]",
            min_value=0, max_value=300,
            value=100, key="single_wear"
        )

    if st.button("Predict Machine Failure", key="single_predict"):

        input_data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Machine Failure Risk Detected!")
        else:
            st.success("✅ No Failure Predicted")

        st.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )


# ---------------------------------
# TAB 2: BULK MACHINE
# ---------------------------------

with tab2:

    st.header("Bulk Machine Prediction")
    st.write("Upload CSV or Excel data for multiple machines.")

    uploaded_file = st.file_uploader(
        "Upload Machine Data",
        type=["csv", "xlsx"],
        key="bulk_upload"
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.endswith(".csv"):
                data = pd.read_csv(uploaded_file)
            else:
                data = pd.read_excel(uploaded_file)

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

            elif data.empty:
                st.error("Uploaded file is empty.")

            else:
                st.subheader("Uploaded Machine Data")
                st.dataframe(data)

                if st.button("Predict All Machines"):

                    predictions = model.predict(
                        data[required_columns]
                    )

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

                    st.subheader("Bulk Prediction Results")
                    st.dataframe(results)

                    st.download_button(
                        "Download Results CSV",
                        data=results.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="machine_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Error: {e}")
