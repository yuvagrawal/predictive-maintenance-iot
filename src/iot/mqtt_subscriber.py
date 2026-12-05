import json
import paho.mqtt.client as mqtt

from src.prediction.predict import load_model, predict_machine

BROKER = "localhost"
PORT = 1883
TOPIC = "factory/machine01/sensors"


def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:
        print("Connected to MQTT Broker!")
        client.subscribe(TOPIC)
        print(f"Subscribed to topic: {TOPIC}")
    else:
        print(f"Connection failed: {reason_code}")


def on_message(client, userdata, message):

    try:
        payload = message.payload.decode("utf-8")
        sensor_reading = json.loads(payload)

        print("\n" + "=" * 50)
        print("NEW SENSOR DATA RECEIVED")
        print("=" * 50)

        for key, value in sensor_reading.items():
            print(f"{key}: {value}")

        sensor_reading.pop("timestamp", None)

        model = userdata["model"]
        threshold = userdata["threshold"]

        result = predict_machine(
            sensor_reading, model, threshold
        )

        print("\nMACHINE PREDICTION")
        print("-" * 50)
        print(f"Failure Probability: {result['failure_probability']}")
        print(f"Decision Threshold: {result['threshold']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Status: {result['status']}")

    except Exception as error:
        print(f"Error processing message: {error}")


def start_subscriber():

    print("Loading trained ML model...")

    model, threshold = load_model()

    print("ML model loaded successfully!")

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="machine01_subscriber",
        userdata={
            "model": model,
            "threshold": threshold
        }
    )

    client.on_connect = on_connect
    client.on_message = on_message

    print("Connecting to MQTT Broker...")
    client.connect(BROKER, PORT, 60)

    try:
        client.loop_forever()

    except KeyboardInterrupt:
        print("\nSubscriber stopped.")
        client.disconnect()


if __name__ == "__main__":
    start_subscriber()
