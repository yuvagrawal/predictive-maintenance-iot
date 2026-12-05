
import random
import time
from datetime import datetime


def generate_sensor_reading():

    reading = {
        "timestamp": datetime.now().isoformat(),

        "Type": random.choice(["L", "M", "H"]),

        "Air temperature [K]": round(
            random.uniform(295, 305), 2
        ),

        "Process temperature [K]": round(
            random.uniform(305, 315), 2
        ),

        "Rotational speed [rpm]": random.randint(
            1200, 1800
        ),

        "Torque [Nm]": round(
            random.uniform(25, 55), 2
        ),

        "Tool wear [min]": random.randint(
            0, 250
        )
    }

    return reading


def start_simulation(interval=3):

    print("Starting IoT Sensor Simulation...")
    print("Press CTRL + C to stop.\n")

    try:
        while True:

            reading = generate_sensor_reading()

            print("-" * 50)
            print("New Sensor Reading")
            print("-" * 50)

            for key, value in reading.items():
                print(f"{key}: {value}")

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\nSensor simulation stopped.")


if __name__ == "__main__":
    start_simulation()
