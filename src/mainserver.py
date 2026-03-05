# Extracted from main server.py to show ML inference logic
import os
import json
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = FastAPI()

# LOAD THE TRAINED BALANCED MODEL
MODEL_PATH = os.path.join(BASE_DIR, 'src', 'activity_model.pkl')
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

ACCEL_SENSITIVITY = 4096.0

# --- PROCESSOR ---
class DataProcessor:
    def __init__(self):
        self.buffer = []

    def add_data(self, data):
        # normalize and add to buffer
        row = {'ax_g': data['acceleration_x']/ACCEL_SENSITIVITY, 
               'ay_g': data['acceleration_y']/ACCEL_SENSITIVITY, 
               'az_g': data['acceleration_z']/ACCEL_SENSITIVITY}
        self.buffer.append(row)
        
        # keep window size to 64
        if len(self.buffer) > 64: 
            self.buffer.pop(0)

    def get_prediction(self):
        if len(self.buffer) < 10: 
            return "Buffering...", 0.0
            
        df = pd.DataFrame(self.buffer)
        
        # extract features same way as training
        feats = {
            'ax_mean': df['ax_g'].mean(), 'ax_std': df['ax_g'].std(),
            'ay_mean': df['ay_g'].mean(), 'ay_std': df['ay_g'].std(),
            'az_mean': df['az_g'].mean(), 'az_std': df['az_g'].std(),
            'pitch_mean': np.degrees(np.arctan2(df['ay_g'].mean(), df['az_g'].mean())),
            'sma': (df['ax_g'].abs() + df['ay_g'].abs() + df['az_g'].abs()).mean()
        }
        
        # run inference
        pred = model.predict(pd.DataFrame([feats]))[0] if model else "Unknown"
        return pred, round(feats['pitch_mean'], 1)

processor = DataProcessor()
connections = set()

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connections.add(ws)
    
    try:
        while True:
            data = await ws.receive_text()
            j = json.loads(data)
            
            # send to processor class
            processor.add_data(j)
            status, pitch = processor.get_prediction()
            
            resp = {
                "status": status, 
                "pitch": pitch
            }
            
            # broadcast back to UI
            for c in list(connections):
                try:
                    await c.send_text(json.dumps(resp))
                except WebSocketDisconnect:
                    connections.remove(c)
                    
    except WebSocketDisconnect:
        print("Disconnected")
