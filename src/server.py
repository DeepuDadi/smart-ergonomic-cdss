import os
import json
import pandas as pd
import numpy as np
import joblib
import uvicorn
import requests
import random
import time
from datetime import datetime
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from starlette.middleware.cors import CORSMiddleware

# ==========================================
#   CONFIG
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_FOLDER = "adl" 
FILE_NAME = "week5_fusion.csv" 
FHIR_BASE_URL = "https://fhirserver.hl7fundamentals.org/fhir"
# ==========================================

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    with open(os.path.join(BASE_DIR, "src", "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
except FileNotFoundError:
    html = "<h1>Error: index.html not found. Check path.</h1>"

MODEL_PATH = os.path.join(BASE_DIR, 'src', 'activity_model.pkl')
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

ACCEL_SENSITIVITY = 4096.0

# --- WEEK 5: DATA FUSION & FHIR ---
def fetch_and_fuse_data():
    """
    Fetches FHIR data AND performs Risk Assessment (Data Fusion).
    """
    context = {}
    risk_level = "Low"
    risk_reason = "Routine monitoring."

    try:
        # 1. PATIENT
        resp = requests.get(f"{FHIR_BASE_URL}/Patient?_format=json&_count=20", timeout=8)
        if resp.status_code == 200 and 'entry' in resp.json():
            p = random.choice(resp.json()['entry'])['resource']
            
            name = p.get('name', [{}])[0]
            full_name = f"{name.get('given', [''])[0]} {name.get('family', '')}".strip()
            
            try:
                b_year = int(p.get('birthDate', '1980').split('-')[0])
                age = datetime.now().year - b_year
            except:
                age = 40

            context['patient'] = {
                "name": full_name,
                "id": p.get('id', '--'),
                "gender": p.get('gender', '--'),
                "age": age
            }
            
            # Risk Rule 1: Age > 60
            if isinstance(age, int) and age > 60:
                risk_level = "Medium"
                risk_reason = "Patient age > 60 increases frailty risk."
        else:
            context['patient'] = {"name": "Unknown", "age": "--"}

        # 2. CONDITIONS
        resp = requests.get(f"{FHIR_BASE_URL}/Condition?_format=json&_count=20", timeout=5)
        conds = []
        if resp.status_code == 200 and 'entry' in resp.json():
            for entry in resp.json()['entry']:
                c = entry['resource'].get('code', {}).get('text')
                if not c and 'coding' in entry['resource'].get('code', {}):
                    c = entry['resource']['code']['coding'][0].get('display')
                if c: conds.append(c)
        
        selected_conds = random.sample(conds, min(2, len(conds))) if conds else []
        context['conditions'] = selected_conds

        # Risk Rule 2: Keywords in Conditions
        for c in selected_conds:
            c_lower = c.lower()
            if "pain" in c_lower or "back" in c_lower or "scoliosis" in c_lower:
                risk_level = "High"
                risk_reason = f"High Risk due to condition: {c}"

        # 3. OBSERVATIONS
        resp = requests.get(f"{FHIR_BASE_URL}/Observation?_format=json&_count=20", timeout=5)
        obs = []
        if resp.status_code == 200 and 'entry' in resp.json():
            for entry in resp.json()['entry']:
                r = entry['resource']
                o_name = r.get('code', {}).get('text', 'Observation')
                val = "N/A"
                if 'valueQuantity' in r:
                    val = f"{r['valueQuantity'].get('value')} {r['valueQuantity'].get('unit','')}"
                obs.append(f"{o_name}: {val}")
        
        selected_obs = random.sample(obs, min(2, len(obs))) if obs else []
        context['observations'] = selected_obs
        
        for o in selected_obs:
            if "BMI" in o or "Body Mass" in o:
                if "3" in o and "kg" in o: 
                    risk_level = "High"
                    risk_reason += " & Elevated BMI."

        # 4. MEDICATIONS (NEW FOR YOUR HTML)
        resp = requests.get(f"{FHIR_BASE_URL}/MedicationRequest?_format=json&_count=20", timeout=5)
        meds = []
        if resp.status_code == 200 and 'entry' in resp.json():
            for entry in resp.json()['entry']:
                m_res = entry['resource']
                # Try multiple paths for medication name since FHIR is deeply nested
                m_name = None
                if 'medicationCodeableConcept' in m_res:
                    m_name = m_res['medicationCodeableConcept'].get('text')
                    if not m_name and 'coding' in m_res['medicationCodeableConcept']:
                        m_name = m_res['medicationCodeableConcept']['coding'][0].get('display')
                elif 'medicationReference' in m_res:
                    m_name = m_res['medicationReference'].get('display', 'Prescribed Medication')
                
                if m_name: meds.append(m_name)
        
        # Pick 1 or 2 random medications, or default if none found
        selected_meds = random.sample(meds, min(2, len(meds))) if meds else ["Acetaminophen 500mg", "Ibuprofen 400mg"]
        context['medications'] = selected_meds

        # Risk Rule 4: Medication Interaction
        for m in selected_meds:
            if "gabapentin" in m.lower() or "oxycodone" in m.lower():
                risk_level = "High"
                risk_reason = "High risk: Patient on pain medication."

        # 5. FUSION RESULT
        context['fusion'] = {
            "risk_level": risk_level,
            "risk_reason": risk_reason,
            "event_time": datetime.now().strftime("%H:%M:%S")
        }

        return context

    except Exception as e:
        print(f"FHIR Fetch Error: {e}")
        return None

# --- SESSION ---
class SessionManager:
    def __init__(self):
        self.start_time = time.time()
        self.total = 0
        self.slouch = 0
        self.good = 0
        self.history = []
        self.full_history = [] 

    def update(self, status, pitch):
        self.total += 1
        if status in ["slouch", "bending", "fatigue"]: 
            self.slouch += 1
        elif status == "good_posture": 
            self.good += 1
            
        self.history.append(pitch)
        self.full_history.append(pitch) 
        
        if len(self.history) > 30: 
            self.history.pop(0)
            
        if len(self.full_history) > 1000:
            self.full_history = self.full_history[::2] 

    def get_report(self):
        dur = int(time.time() - self.start_time)
        s_pct = int((self.slouch/self.total)*100) if self.total else 0
        score = 100 - s_pct
        ex = ["Shoulder Rolls"] if score > 80 else ["Chin Tucks", "Wall Angels", "Walk 5 mins"]
        
        return {
            "duration_sec": dur, 
            "score": score, 
            "slouch_pct": s_pct, 
            "good_pct": 100-s_pct, 
            "exercises": ex, 
            "graph_data": self.history,
            "full_graph_data": self.full_history 
        }

session = SessionManager()

# --- PROCESSOR ---
class DataProcessor:
    def __init__(self):
        self.buffer = []
        self.csv_buffer = [] 
        self.base_dir = os.path.join(BASE_DIR, "data", TARGET_FOLDER)
        os.makedirs(self.base_dir, exist_ok=True)
        self.filepath = os.path.join(self.base_dir, FILE_NAME)

    def add_data(self, data):
        self.data_buffer = data
        row = {'ax_g': data['acceleration_x']/ACCEL_SENSITIVITY, 'ay_g': data['acceleration_y']/ACCEL_SENSITIVITY, 'az_g': data['acceleration_z']/ACCEL_SENSITIVITY}
        self.buffer.append(row)
        self.csv_buffer.append(data)
        if len(self.buffer) > 64: self.buffer.pop(0)

    def get_prediction(self):
        if len(self.buffer) < 10: return "Buffering...", 0.0
        df = pd.DataFrame(self.buffer)
        feats = {
            'ax_mean': df['ax_g'].mean(), 'ax_std': df['ax_g'].std(),
            'ay_mean': df['ay_g'].mean(), 'ay_std': df['ay_g'].std(),
            'az_mean': df['az_g'].mean(), 'az_std': df['az_g'].std(),
            'pitch_mean': np.degrees(np.arctan2(df['ay_g'].mean(), df['az_g'].mean())),
            'sma': (df['ax_g'].abs() + df['ay_g'].abs() + df['az_g'].abs()).mean()
        }
        pred = model.predict(pd.DataFrame([feats]))[0] if model else "Unknown"
        return pred, round(feats['pitch_mean'], 1)

    def save_csv(self):
        if not self.csv_buffer: return
        df = pd.DataFrame(self.csv_buffer)
        df.to_csv(self.filepath, mode='a', header=not os.path.exists(self.filepath), index=False)
        self.csv_buffer = []

processor = DataProcessor()
connections = set()

@app.get("/")
async def get(): return HTMLResponse(html)

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connections.add(ws)
    fhir_data = None
    triggered = False
    
    try:
        while True:
            data = await ws.receive_text()
            j = json.loads(data)
            j["timestamp"] = datetime.now().strftime("%H:%M:%S.%f")
            
            processor.add_data(j)
            status, pitch = processor.get_prediction()
            
            if not triggered and status in ["slouch", "fatigue"]:
                fhir_data = fetch_and_fuse_data() 
                triggered = True

            if status != "Buffering...": session.update(status, pitch)
            if len(processor.csv_buffer) >= 50: processor.save_csv()

            resp = {
                "raw": j, "status": status, "pitch": pitch,
                "fhir": fhir_data, "report": session.get_report()
            }
            for c in list(connections):
                try:
                    await c.send_text(json.dumps(resp))
                except WebSocketDisconnect:
                    connections.remove(c)
            
    except WebSocketDisconnect:
        processor.save_csv()

if __name__ == "__main__":
    # Added ws_ping_interval=None and ws_ping_timeout=None to fix the keepalive error
    uvicorn.run(app, host="0.0.0.0", port=8000, ws_ping_interval=None, ws_ping_timeout=None)
