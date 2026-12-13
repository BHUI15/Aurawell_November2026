"""AuraWell Mood Predictor - Solution"""

import datetime

import requests
import streamlit as st

MLFLOW_ENDPOINT = "http://localhost:5000/invocations"

st.set_page_config(page_title="AuraWell Predictor", page_icon="🧘")
st.title("🧘 AuraWell Mood Predictor")
st.write("Enter smart-watch telemetry data to get an instant mood prediction.")

# 1. Wrapped in an st.form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        user_id = st.text_input("User ID", value="user_001", key="User ID")
    with col2:
        date_val = st.date_input(
            "Record Date", value=datetime.date.today(), key="Record Date"
        )

    st.divider()
    st.write("**Activity & Health Metrics**")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        steps = st.number_input("Steps", min_value=0, value=5000, step=500, key="Steps")
    with c2:
        # 2. Added selectbox
        activity_level = st.selectbox(
            "Activity Level",
            ["Sedentary", "Active", "Highly Active"],
            key="Activity Level",
        )
    with c3:
        # 3. Added number_input
        sleep_hours = st.number_input(
            "Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, key="Sleep Hours"
        )
    with c4:
        sleep_score = st.number_input(
            "Sleep Score", min_value=0, max_value=100, value=80, key="Sleep Score"
        )

    hr_avg = st.number_input(
        "Avg Heart Rate", min_value=40, max_value=200, value=75, key="Avg Heart Rate"
    )

    # 4. Form submit button
    submit_button = st.form_submit_button(
        "Predict Mood", type="primary", key="Predict Mood"
    )

# 5. Check if button is pressed
if submit_button:
    payload = {
        "dataframe_split": {
            "columns": [
                "user_id",
                "date",
                "steps",
                "activity_level",
                "sleep_hours",
                "sleep_score",
                "heart_rate_avg",
            ],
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

    # 6. Added spinner
    with st.spinner("Analyzing telemetry..."):
        try:
            response = requests.post(
                MLFLOW_ENDPOINT,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()  # Ensures 4xx/5xx errors are caught
            prediction = response.json()["predictions"][0]

            # 7. Added balloons
            st.balloons()
            st.success(f"### Predicted Mood Score: {prediction:.2f}/10")

        except Exception as e:
            st.error(f"Could not connect to model. Error: {e}")
            st.info("Demo mode active. Mock Score: 8.5/10")
