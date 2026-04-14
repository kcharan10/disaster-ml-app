import streamlit as st
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="AI Disaster Preparedness & Response",
    page_icon="🌊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "flood_risk_model.joblib"

ACTIONS = {
    "Low": [
        "Monitor weather updates every 3 hours",
        "Keep emergency numbers and torch ready",
        "Stay indoors during intense rain"
    ],
    "Medium": [
        "Prepare an evacuation kit and charge devices",
        "Move valuables to higher shelves",
        "Avoid riverbanks and waterlogged roads"
    ],
    "High": [
        "Evacuate low-lying areas immediately",
        "Inform local authorities and neighbors",
        "Shut off electricity if water starts entering the house"
    ]
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def score_to_level(probability_percent: int) -> str:
    if probability_percent < 40:
        return "Low"
    if probability_percent < 70:
        return "Medium"
    return "High"


def show_result(level: str, severity_score: int, model_result, recommendations: list[str]) -> None:
    if level == "Low":
        st.success(f"Low Risk")
    elif level == "Medium":
        st.warning(f"Medium Risk")
    else:
        st.error(f"High Risk")

    st.markdown(f"**Severity Score:** {severity_score}/100")
    st.markdown(f"**Model Predicted Class:** {model_result}")

    st.subheader("Recommended Actions")
    for item in recommendations:
        st.write(f"- {item}")


def main():
    st.title("🌊 AI Disaster Preparedness & Response")
    st.caption("Flood Risk Prediction System for early warning and response support")

    try:
        model = load_model()
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Enter Live Conditions")

        rainfall_mm = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, value=80.0, step=0.1)
        river_level_m = st.number_input("River Level (m)", min_value=0.0, max_value=50.0, value=7.5, step=0.1)
        soil_moisture_pct = st.number_input("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=62.0, step=0.1)
        drainage_index = st.number_input("Drainage Index (0-100)", min_value=0.0, max_value=100.0, value=48.0, step=0.1)
        elevation_risk = st.number_input("Elevation Risk (0-100)", min_value=0.0, max_value=100.0, value=55.0, step=0.1)
        prev_24h_rainfall_mm = st.number_input("Previous 24h Rainfall (mm)", min_value=0.0, max_value=1000.0, value=70.0, step=0.1)

        predict = st.button("Predict Risk", use_container_width=True)

    with right:
        st.subheader("Prediction Output")

        if predict:
            try:
                features = np.array([[
                    rainfall_mm,
                    river_level_m,
                    soil_moisture_pct,
                    drainage_index,
                    elevation_risk,
                    prev_24h_rainfall_mm
                ]])

                prediction = model.predict(features)[0]
                probabilities = model.predict_proba(features)[0]
                severity_score = int(round(float(np.max(probabilities)) * 100))
                result = score_to_level(severity_score)
                recommendations = ACTIONS[result]

                show_result(result, severity_score, prediction, recommendations)

            except Exception as e:
                st.error(f"Prediction failed: {e}")
        else:
            st.info("Enter the values and click **Predict Risk** to generate the disaster alert.")

    st.divider()
    st.markdown(
        "Hackathon prototype: combines flood-risk prediction with action-based response guidance."
    )


if __name__ == "__main__":
    main()