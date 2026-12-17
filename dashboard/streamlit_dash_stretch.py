import datetime

import pandas as pd
import requests
import streamlit as st

# The URL where your Docker container/MLflow server is serving the model.
# The lab maps the container's serving port to 5001 on the host.
MLFLOW_ENDPOINT = "http://localhost:5000/invocations"

REQUIRED_COLUMNS = [
    "user_id",
    "date",
    "steps",
    "activity_level",
    "sleep_hours",
    "sleep_score",
    "heart_rate_avg",
]

st.set_page_config(page_title="AuraWell Mood Predictor", page_icon="🧘", layout="wide")

st.title("🧘 AuraWell Mood Predictor")
st.write(
    """
    Welcome to the AuraWell production dashboard. This tool allows you to interact 
    with our mood-prediction model via single-entry forms or bulk CSV uploads.
    """
)


tab1, tab2 = st.tabs(["Individual Prediction", "Bulk CSV Prediction"])

# --- TAB 1: INDIVIDUAL PREDICTION ---
with tab1:
    st.subheader("Single User Telemetry")
    st.write(
        "Fill in the telemetry data for a single user to get an instant prediction."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            user_id = st.text_input(
                "User ID", value="user_001", help="Unique identifier for the user."
            )
        with col2:
            date_val = st.date_input("Record Date", value=datetime.date.today())

        st.divider()
        st.write("**Activity & Health Metrics**")
        c1, c2, c3, c4, c5 = st.columns(5)  # Adjusted for better fit
        with c1:
            steps = st.number_input("Steps", min_value=0, value=5000, step=500)
        with c2:
            activity_level = st.selectbox(
                "Activity Level",
                options=["Sedentary", "Active", "Highly Active"],
                index=1,
            )
        with c3:
            sleep_hours = st.number_input(
                "Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.5
            )
        with c4:
            sleep_score = st.number_input(
                "Sleep Score", min_value=0, max_value=100, value=80
            )
        with c1:  # Wrapping back to first col for heart rate
            hr_avg = st.number_input(
                "Avg Heart Rate", min_value=40, max_value=200, value=75
            )

        submit_single = st.form_submit_button("Predict Mood", type="primary")

    if submit_single:
        payload = {
            "dataframe_split": {
                "columns": REQUIRED_COLUMNS,
                "data": [
                    [
                        user_id,
                        str(date_val),
                        steps,
                        activity_level,
                        sleep_hours,
                        sleep_score,
                        hr_avg,
                    ]
                ],
            }
        }

        with st.spinner("Analyzing telemetry..."):
            try:
                response = requests.post(
                    MLFLOW_ENDPOINT,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )
                response.raise_for_status()
                prediction = response.json()["predictions"][0]

                st.balloons()
                st.success(f"### Predicted Mood Score: {prediction:.2f}")
                st.info("Score scale: 1 (Low) to 10 (High).")

            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as e:
                st.error(f"Prediction failed: {e}")


# --- TAB 2: BULK CSV PREDICTION ---
with tab2:
    st.subheader("Bulk Processing")
    st.write("Upload a CSV file containing multiple user records for processing.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            # Verification: Check if all required columns are present
            missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

            if missing:
                st.error(
                    f"Malformed CSV! Missing required columns: {', '.join(missing)}"
                )
                st.info(f"The CSV must contain: {', '.join(REQUIRED_COLUMNS)}")
            else:
                st.write("### Data Preview")
                st.dataframe(df.head(), use_container_width=True)

                if st.button("Process Bulk Predictions", type="primary"):
                    # MLflow expects dataframe_split format
                    # We ensure only the required columns are sent, in correct order
                    payload_df = df[REQUIRED_COLUMNS].copy()

                    # Convert dates to string to ensure JSON serializability
                    if "date" in payload_df.columns:
                        payload_df["date"] = payload_df["date"].astype(str)

                    payload = {
                        "dataframe_split": {
                            "columns": payload_df.columns.tolist(),
                            "data": payload_df.values.tolist(),
                        }
                    }

                    with st.spinner(f"Processing {len(df)} records..."):
                        response = requests.post(
                            MLFLOW_ENDPOINT,
                            json=payload,
                            headers={"Content-Type": "application/json"},
                            timeout=30,
                        )
                        response.raise_for_status()
                        predictions = response.json()["predictions"]

                        # Append results to the original dataframe
                        df["predicted_mood_score"] = predictions

                        st.success("Processing Complete!")
                        st.dataframe(df, use_container_width=True)

                        # Provide download link
                        csv_data = df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Download Predictions as CSV",
                            data=csv_data,
                            file_name="aurawell_predictions.csv",
                            mime="text/csv",
                        )

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as e:
            st.error(f"Error processing file: {e}")

    # Add a helpful template section
    with st.expander("View CSV Schema Requirements"):
        st.write("Your CSV should follow this format:")
        example_df = pd.DataFrame(
            [
                ["user_001", "2024-03-25", 8500, "Active", 7.5, 85, 72],
                ["user_002", "2024-03-25", 2000, "Sedentary", 5.0, 45, 88],
            ],
            columns=pd.Index(REQUIRED_COLUMNS),
        )
        st.table(example_df)
