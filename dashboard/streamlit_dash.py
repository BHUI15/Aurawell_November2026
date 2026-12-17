import datetime

import requests
import streamlit as st
from coach import get_coach_advice
from pydantic_ai.exceptions import ModelAPIError

# The URL where your Docker container/MLflow server is serving the model
# Note: GEMINI.md recommends port 5001 for model serving
MLFLOW_ENDPOINT = "http://127.0.0.1:5000/invocations"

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
    Welcome to the AuraWell production dashboard. Fill in the telemetry data for a
    single user to get an instant mood prediction.
    """
)

st.subheader("Single User Telemetry")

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
    c1, c2, c3, c4, c5 = st.columns(5)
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
    with c1:
        hr_avg = st.number_input(
            "Avg Heart Rate", min_value=40, max_value=200, value=75
        )

    col_sub1, col_sub2 = st.columns(2)
    with col_sub1:
        submit_basic = st.form_submit_button(
            "Predict Mood (Basic)", type="secondary"
        )
    with col_sub2:
        submit_advice = st.form_submit_button(
            "Predict Mood & Get Wellness Advice", type="primary"
        )

if submit_basic or submit_advice:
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

            if submit_advice:
                mood_normalized = prediction / 10.0
                advice_failed = False
                try:
                    advice = get_coach_advice(mood_normalized)
                except ModelAPIError as e:
                    st.error(f"Could not generate wellness advice: {e}")
                    advice = None
                    advice_failed = True
                if advice:
                    st.divider()
                    st.warning("### 🧘 Wellness Coach Suggestion")
                    st.write(f"**Summary:** {advice.mood_summary}")
                    st.write("**Recommended Actions:**")
                    for action in advice.actions:
                        st.write(f"- {action}")
                    st.info(
                        f"Recommended break: {advice.recommended_break_duration} minutes"
                    )
                elif not advice_failed:
                    st.info("No immediate wellness intervention required.")

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as e:
            st.error(f"Prediction failed: {e}")
