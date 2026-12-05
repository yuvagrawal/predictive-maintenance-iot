import json
import time
import paho.mqtt.client as mqtt

from src.iot.sensor_simulator import generate_sensor_reading


BROKER = "localhost"
PORT = 1883
TOPIC = "factory/machine01/sensors"


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connected to MQTT Broker!")
    else:
        print(f"Connection failed: {reason_code}")


def start_publisher():

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="machine01_publisher"
    )

    client.on_connect = on_connect

    print("Connecting to MQTT Broker...")
    client.connect(BROKER, PORT, 60)

    client.loop_start()

    try:
        while True:

            reading = generate_sensor_reading()

            message = json.dumps(reading)

            client.publish(TOPIC, message)

            print(f"\nPublished: {message}")

            time.sleep(3)

    except KeyboardInterrupt:
        print("\nPublisher stopped.")

    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    start_publisher()
