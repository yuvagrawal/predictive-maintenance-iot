# Predictive Maintenance Using IoT and Machine Learning

An end-to-end predictive maintenance system that combines IoT sensor simulation, MQTT-based communication, Machine Learning, and a real-time Streamlit dashboard to monitor machine conditions and predict potential failures.

## Overview

Unexpected machine failures can lead to production downtime, increased maintenance costs, and reduced operational efficiency.

This project demonstrates an AI-powered predictive maintenance pipeline that continuously receives simulated machine sensor readings, processes them using a trained Random Forest model, and identifies machines that may require maintenance.

The system uses MQTT for real-time sensor communication and Streamlit for live monitoring and visualization.

## Architecture

```text
        IoT Sensor Simulator
                 |
                 v
          MQTT Publisher
                 |
                 v
          Mosquitto Broker
                 |
                 v
          MQTT Subscriber
                 |
                 v
       Trained Random Forest
                 |
                 v
        Failure Prediction
                 |
                 v
       Streamlit Dashboard
```

The dashboard independently subscribes to the MQTT topic and performs predictions using the same trained model.

## Features

- **Machine Learning:** Random Forest classifier trained on the AI4I 2020 Predictive Maintenance Dataset.
- **Threshold Optimization:** Decision threshold tuned to prioritize failure detection.
- **IoT Simulation:** Generates simulated machine sensor readings.
- **MQTT Communication:** Uses the Mosquitto broker and Paho MQTT client for real-time message exchange.
- **Real-time Prediction:** Predicts machine failure probability from incoming sensor readings.
- **Live Dashboard:** Displays sensor readings, failure probability, maintenance alerts, and sensor trends.
- **Model Persistence:** Saves the trained model and optimized threshold using Joblib, avoiding retraining during normal execution.
- **Model Loading Optimization:** Loads the trained model once per application process rather than for every incoming reading.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| IoT Communication | MQTT, Paho MQTT |
| MQTT Broker | Eclipse Mosquitto |
| Dashboard | Streamlit |
| Visualization | Streamlit Charts |

## Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository.

The dataset contains 10,000 records with machine operating parameters and failure labels.

Selected input features:

- Type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

The target variable is `Machine failure`.

Identifier columns and failure-mode indicators were excluded to avoid data leakage.

Dataset class distribution:

- Normal observations: 96.61%
- Failure observations: 3.39%

Because the dataset is highly imbalanced, accuracy alone is not sufficient for evaluating model performance.

Dataset source: [UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

## Model Training and Evaluation

Two classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest

Random Forest was selected as the final model.

A decision threshold was optimized using a validation split from the training data, targeting a recall of approximately 80%.

The selected threshold was **0.0933**.

### Model Performance

| Metric | Logistic Regression | Tuned Random Forest |
|---|---:|---:|
| Accuracy | 82.70% | 95.15% |
| Precision | 14.36% | 40.27% |
| Recall | 82.35% | 88.24% |
| F1 Score | 0.2445 | 0.5530 |

The tuned Random Forest detects a larger proportion of actual failures while accepting more false-positive predictions.

The model and optimized threshold are saved together in:

```text
models/random_forest_bundle.joblib
```

The saved bundle allows the application to perform predictions without retraining the model.

## Project Structure

```text
predictive-maintenance-iot/
│
├── data/
│   └── raw/
│       └── ai4i2020.csv
│
├── models/
│   ├── random_forest.joblib
│   ├── random_forest_bundle.joblib
│   ├── logistic_regression.joblib
│
├── src/
│   ├── preprocessing/
│   │   └── data_preprocessing.py
│   │
│   ├── training/
│   │   ├── train_model.py
│   │   └── evaluate_model.py
│   │
│   ├── prediction/
│   │   └── predict.py
│   │
│   ├── iot/
│   │   ├── sensor_simulator.py
│   │   ├── mqtt_publisher.py
│   │   └── mqtt_subscriber.py
│   │
│   └── dashboard/
│       └── app.py
│
├── config/
├── requirements.txt
├── README.md
├── .gitignore
└── main.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/yuvagrawal/predictive-maintenance-iot.git

cd predictive-maintenance-iot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Mosquitto

Install the Eclipse Mosquitto MQTT broker on your system.

On Windows, after installation, start its service from an Administrator CMD:

```cmd
net start mosquitto
```

The application uses the local MQTT broker at `localhost:1883`.

## Running the Application

Open separate terminal windows for the publisher and dashboard.

### 1. Start the MQTT Publisher

```bash
python -m src.iot.mqtt_publisher
```

The publisher generates simulated machine sensor readings and publishes them to:

```text
factory/machine01/sensors
```

### 2. Start the Streamlit Dashboard

```bash
streamlit run src/dashboard/app.py
```

Open the dashboard in your browser:

```text
http://localhost:8501
```

### 3. Optional: Start the MQTT Subscriber

To view incoming sensor readings and predictions in the terminal:

```bash
python -m src.iot.mqtt_subscriber
```

The dashboard independently subscribes to the same MQTT topic, so the terminal subscriber is optional.

## Retraining the Model

The repository includes the previously trained model bundle, so retraining is not required for normal execution.

To train the models again after modifying the dataset or training configuration:

```bash
python -m src.preprocessing.data_preprocessing
python -m src.training.train_model
```

The training process saves the updated Random Forest pipeline and optimized decision threshold in the `models/` directory.

## Limitations

- Sensor readings are simulated rather than collected from physical IoT hardware.
- The model is trained on the AI4I 2020 dataset and has not been validated on real industrial machinery.
- The dataset contains relatively few failure observations.
- The current application does not include persistent historical data storage.
- Predictions are intended for demonstration and educational purposes, not as a production-grade industrial safety or maintenance system.

## Future Improvements

- Integration with physical IoT sensors.
- Persistent storage of historical sensor readings.
- Deployment on a cloud or edge computing platform.
- Monitoring and evaluation using real-world machine data.

---

**Author:** Yuvraj Agrawal

**GitHub:** [yuvagrawal](https://github.com/yuvagrawal)