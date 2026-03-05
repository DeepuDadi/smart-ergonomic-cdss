import pandas as pd
import numpy as np
import glob
import os
from scipy.signal import butter, filtfilt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. SETUP & CONFIGURATION
DATA_FOLDERS = [
    os.path.join(BASE_DIR, 'data', 'adl'),
    os.path.join(BASE_DIR, 'data', 'posture')
]

# Hardware Constants
GYRO_SENSITIVITY = 16.4
ACCEL_SENSITIVITY = 4096.0
FS = 32.0 


# 2. HELPER FUNCTIONS

def low_pass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    data = data.ffill().bfill() 
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

def get_label_from_filename(filepath):
    path_lower = filepath.lower()
    
    if 'bending' in path_lower: return 'bending'
    if 'walking' in path_lower: return 'walking'
    if 'fatigue' in path_lower: return 'fatigue'
    
    if 'slouch' in path_lower: return 'slouch'
    if 'perfect' in path_lower or 'good' in path_lower: return 'good_posture'
    if 'posture' in path_lower: return 'general_posture'
    
    return 'unknown'


# 3. MAIN PROCESSING LOOP

all_raw_data = []      
all_feature_data = []  


csv_files = []
for folder in DATA_FOLDERS:
    
    found = glob.glob(os.path.join(folder, '**', '*.csv'), recursive=True)
    csv_files.extend(found)

print(f"Found {len(csv_files)} CSV files total. Starting processing...")

for file in csv_files:
    print(f"Processing: {os.path.basename(file)}")
    try:
        # a. LOAD DATA
        df = pd.read_csv(file, header=0)
        
        df.columns = ['timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'original_label'][:len(df.columns)]
        
        # b. CLEANING (G-Force Conversion)
        df['ax_g'] = df['ax'] / ACCEL_SENSITIVITY
        df['ay_g'] = df['ay'] / ACCEL_SENSITIVITY
        df['az_g'] = df['az'] / ACCEL_SENSITIVITY
        
        # Low Pass Filter
        df['ax_g'] = low_pass_filter(df['ax_g'], 3.0, FS)
        df['ay_g'] = low_pass_filter(df['ay_g'], 3.0, FS)
        df['az_g'] = low_pass_filter(df['az_g'], 3.0, FS)

        # c. ADD METADATA
        label = get_label_from_filename(file)
        subject_id = os.path.basename(file).split('.')[0] 
        
        df['label'] = label
        df['subject'] = subject_id
        
        # APPEND TO RAW DATASET 
        raw_subset = df[['ax_g', 'ay_g', 'az_g', 'label', 'subject']]
        all_raw_data.append(raw_subset)
        
        # d. FEATURE EXTRACTION 
        window_size = 64  # 2 seconds
        overlap = 32      # 1 second overlap
        
        for start in range(0, len(df) - window_size, overlap):
            end = start + window_size
            window = df.iloc[start:end]
            
            features = {
                'label': label,
                'subject': subject_id,
                'ax_mean': window['ax_g'].mean(),
                'ax_std': window['ax_g'].std(),
                'ay_mean': window['ay_g'].mean(),
                'ay_std': window['ay_g'].std(),
                'az_mean': window['az_g'].mean(),
                'az_std': window['az_g'].std(),
                'pitch_mean': np.degrees(np.arctan2(window['ay_g'].mean(), window['az_g'].mean())),
                'sma': (window['ax_g'].abs() + window['ay_g'].abs() + window['az_g'].abs()).mean()
            }
            all_feature_data.append(features)
            
    except Exception as e:
        print(f"Skipping {file}: {e}")


# 4. SAVE FINAL DATASETS

print("-" * 30)

if all_raw_data:
    master_raw = pd.concat(all_raw_data, ignore_index=True)
    master_raw.to_csv('MASTER_RAW_DATA.csv', index=False)
    print(f"SAVED: MASTER_RAW_DATA.csv ({len(master_raw)} rows)")
    print("Columns: ax_g, ay_g, az_g, label, subject")

if all_feature_data:
    master_features = pd.DataFrame(all_feature_data)
    master_features.to_csv('MASTER_FEATURES_DATA.csv', index=False)
    print(f"SAVED: MASTER_FEATURES_DATA.csv ({len(master_features)} windows)")
    print("Columns: label, ax_mean, ax_std, pitch_mean... etc.")
    print("\nClass Balance:")
    print(master_features['label'].value_counts())
