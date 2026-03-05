# Smart Ergonomic Clinical Decision Support System

## Project Overview

This project is a real-time IoT-based posture monitoring and clinical decision support system. It uses an ESP32 microcontroller with an MPU6050 IMU sensor to stream live movement data to a FastAPI backend. The backend processes this data, applies a Random Forest machine learning model to classify posture, and integrates patient Electronic Health Record (EHR) data via FHIR APIs. The system provides ergonomic risk assessments and displays live analytics and patient info on a web dashboard.

---

## Workspace & File Setup

- **src/server.py**  
  The main FastAPI backend.  
  - Handles WebSocket connections for real-time IMU data streaming.
  - Runs the Random Forest ML model for posture prediction.
  - Fetches and fuses EHR data from FHIR APIs for clinical context.
  - Serves the frontend dashboard.

- **src/trainingdata.py**  
  Data preprocessing and model training script.  
  - Cleans and balances the dataset.
  - Extracts features (e.g., pitch, SMA, statistical metrics).
  - Trains and saves the Random Forest model (`activity_model.pkl`).

- **src/week3_batch_processing.py** and **src/week3analysis1.py**  
  Data analysis and filtering scripts.  
  - Apply Butterworth low-pass filters to remove sensor noise.
  - Extract features like pitch angle and signal magnitude area (SMA).
  - Analyze and visualize posture/fatigue metrics.

- **src/rocgraphs.py**  
  Generates ROC and learning curves to evaluate model performance.

- **src/index.html**  
  The frontend dashboard.  
  - Visualizes live pitch, posture status, and session analytics.
  - Displays FHIR patient data and ergonomic risk levels.

- **data/**  
  Contains all raw and processed CSV data used for training and analysis.

- **src/activity_model.pkl**  
  The trained Random Forest model used by the backend for live predictions.

---

## Prerequisites

To set up the environment, run the following commands in your terminal:

```sh
python -m venv .venv
# For Windows:
.venv\Scripts\activate
pip install fastapi uvicorn pandas scikit-learn websockets requests joblib matplotlib
```

---

## How to Run It (Step-by-Step)


**Step 1: Data Processing & Model Training (Optional)**  
If you want to see how the model was built or retrain it:
- Run the data processing and training scripts:
  - `python src/week3_batch_processing.py` (processes raw IMU CSVs, extracts features)
  - `python src/trainingdata.py` (balances data, trains Random Forest, saves model)
  - `python src/week3analysis1.py`(Data visualisation)
  - `python src/rocgraphs.py`(possible false positives over a period of time)

**Step 2: Hardware Setup**  
- Power on the ESP32 device with the MPU6050 sensor.
- Ensure it is configured to connect to your WiFi and the correct WebSocket server address/port (see `src/main.cpp` for settings).
-Intially we must upload the code in main.cpp onto our breadboard

**Step 3: Start the FastAPI Server**  
- In your terminal, activate your virtual environment and run:
  - `uvicorn src.server:app --host 0.0.0.0 --port 8000`

**Step 4: Open the Dashboard**  
- Go to [http://localhost:8000](http://localhost:8000) in your web browser.localhost-corresponding connected wifi ip address

**Step 5: What to Expect**  
- The dashboard will show:
  - **Live pitch tracking** (forward tilt in degrees)
  - **Posture status** (good, slouch, fatigue, etc.)
  - **Session analytics** (ergonomic score, posture breakdown, suggested exercises)
  - **FHIR patient data** (conditions, vitals, medications, and risk assessment) when an adverse event is detected
  - **some reports**(pitch graph for the session and the piechart on posture status)

**Note:**  
- All data and model files are stored in the `data/` and `src/` folders.
- You may need to update WiFi and server IP settings in `src/main.cpp` and `src/index.html` for your local network.


