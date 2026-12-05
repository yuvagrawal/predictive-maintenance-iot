import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import threading
from collections import deque

import pandas as pd
import streamlit as st
import paho.mqtt.client as mqtt

from src.prediction.predict import load_model, predict_machine


BROKER = "localhost"
PORT = 1883
TOPIC = "factory/machine01/sensors"


# --------------------------------------------------
# MQTT CONNECTION
# --------------------------------------------------

@st.cache_resource
def get_mqtt_data():

    readings = deque(maxlen=100)
    lock = threading.Lock()

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print("Dashboard connected to MQTT Broker!")
            client.subscribe(TOPIC)
        else:
            print(f"MQTT connection failed: {reason_code}")

    def on_message(client, userdata, message):
        try:
            payload = message.payload.decode("utf-8")
            reading = json.loads(payload)

            with lock:
                readings.append(reading)

        except Exception as error:
            print(f"Message error: {error}")

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="machine01_dashboard"
    )

    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(BROKER, PORT, 60)
    client.loop_start()

    return readings, lock


# --------------------------------------------------
# LOAD ML MODEL ONCE
# --------------------------------------------------

@st.cache_resource
def get_ml_model():
    return load_model()


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Predictive Maintenance Dashboard")

st.caption(
    "Real-time machine monitoring using MQTT and Random Forest"
)

try:
    readings, lock = get_mqtt_data()
    model, threshold = get_ml_model()

except Exception as error:
    st.error(f"Initialization error: {error}")
    st.stop()


@st.fragment(run_every="2s")
def display_dashboard():

    with lock:
        history = list(readings)

    if not history:
        st.info(
            "Waiting for sensor data... "
            "Please start the MQTT publisher."
        )
        return

    df = pd.DataFrame(history)

    # Get latest sensor reading
    latest = df.iloc[-1].to_dict()

    # Prepare input for ML model
    sensor_input = {
        key: latest[key]
        for key in [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    }

    # Predict machine condition
    result = predict_machine(
        sensor_input,
        model,
        threshold
    )

    st.subheader("Current Machine Status")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Failure Probability",
        f"{result['failure_probability'] * 100:.2f}%"
    )

    col2.metric(
        "Decision Threshold",
        f"{threshold * 100:.2f}%"
    )

    col3.metric(
        "Total Readings",
        len(df)
    )

    if result["prediction"] == 1:
        st.error("🚨 MAINTENANCE REQUIRED")
    else:
        st.success("✅ MACHINE STATUS: NORMAL")

    st.divider()

    # ----------------------------------------------
    # SENSOR READINGS
    # ----------------------------------------------

    st.subheader("Live Sensor Readings")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Air Temperature",
        f"{latest['Air temperature [K]']} K"
    )

    col2.metric(
        "Process Temperature",
        f"{latest['Process temperature [K]']} K"
    )

    col3.metric(
        "Rotational Speed",
        f"{latest['Rotational speed [rpm]']} RPM"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Torque",
        f"{latest['Torque [Nm]']} Nm"
    )

    col2.metric(
        "Tool Wear",
        f"{latest['Tool wear [min]']} min"
    )

    st.divider()

    # ----------------------------------------------
    # SENSOR TREND CHARTS
    # ----------------------------------------------

    st.subheader("Sensor Trends")

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.set_index("timestamp")

    st.write("Temperature Trends")
    st.line_chart(
        df[
            [
                "Air temperature [K]",
                "Process temperature [K]"
            ]
        ]
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("Rotational Speed")
        st.line_chart(df[["Rotational speed [rpm]"]])

    with col2:
        st.write("Torque")
        st.line_chart(df[["Torque [Nm]"]])

    st.write("Tool Wear")
    st.line_chart(df[["Tool wear [min]"]])

    st.divider()

    # ----------------------------------------------
    # RECENT SENSOR DATA
    # ----------------------------------------------

    st.subheader("Recent Sensor Readings")

    display_df = pd.DataFrame(history[-10:])

    st.dataframe(
        display_df.iloc[::-1],
        use_container_width=True,
        hide_index=True
    )


display_dashboard()
