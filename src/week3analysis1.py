import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.signal import butter, filtfilt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. SETUP & CONFIGURATION
file_path = os.path.join(BASE_DIR, 'data', 'posture', 'fatiguesubject2.csv') 
GYRO_SENSITIVITY = 16.4    # MPU6050_GYRO_FS_2000
ACCEL_SENSITIVITY = 4096.0 # MPU6050_ACCEL_FS_8

# 2. LOAD & PREPROCESS DATA
df = pd.read_csv(file_path, header=0)
df.columns = ['timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'label']

# Auto-detect Sampling Rate
df['timestamp'] = pd.to_datetime(df['timestamp'])
dt_list = df['timestamp'].diff().dt.total_seconds()
fs = 1.0 / dt_list.mean()
print(f"--- CONFIGURATION ---")
print(f"Detected fs: {fs:.2f} Hz")

# Convert to Physical Units
df['ax_g'] = df['ax'] / ACCEL_SENSITIVITY
df['ay_g'] = df['ay'] / ACCEL_SENSITIVITY
df['az_g'] = df['az'] / ACCEL_SENSITIVITY

# Low Pass Filter (Butterworth)
def low_pass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    data = data.ffill().bfill() 
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

cutoff = 3.0 
df['ax_filt'] = low_pass_filter(df['ax_g'], cutoff, fs)
df['ay_filt'] = low_pass_filter(df['ay_g'], cutoff, fs)
df['az_filt'] = low_pass_filter(df['az_g'], cutoff, fs)


# 3. PITCH CALCULATION (Feature Extraction)

df['pitch_raw'] = np.arctan2(df['ay_g'], df['az_g']) * 180 / np.pi

df['pitch_clean'] = np.arctan2(df['ay_filt'], df['az_filt']) * 180 / np.pi


# 4. FATIGUE METRICS (Feature Extraction)
window_sec = 5
window_size = int(window_sec * fs)

df['pitch_std'] = df['pitch_clean'].rolling(window=window_size).std()


# 5. STATISTICAL ANALYSIS (Printing Numbers)
print("\n--- STATISTICAL ANALYSIS RESULTS ---")
print(f"1. PITCH ANGLE (The Corrector)")
print(f"   Mean Pitch: {df['pitch_clean'].mean():.2f} degrees")
print(f"   Min Pitch:  {df['pitch_clean'].min():.2f} degrees")
print(f"   Max Pitch:  {df['pitch_clean'].max():.2f} degrees")

print(f"\n2. FATIGUE METRICS (The Novelty)")
n = len(df)
rest_data = df['pitch_std'].iloc[int(0.1*n):int(0.4*n)]
fatigue_data = df['pitch_std'].iloc[int(0.7*n):]
print(f"   Avg Fidgeting (Rest Phase):   {rest_data.mean():.4f} deg")
print(f"   Avg Fidgeting (Fatigue Phase): {fatigue_data.mean():.4f} deg")


# 6. VISUALIZATION
# Figure 1: Noise Removal (Raw vs Filtered Accel)
plt.figure(figsize=(12, 6))
plt.plot(df['ax_g'], label='Raw Accel X (Noisy)', color='lightblue', alpha=0.6)
plt.plot(df['ax_filt'], label='Filtered Accel X (Clean)', color='blue', linewidth=2)
plt.title(f"Step 1: Noise Removal (Low Pass Filter)")
plt.xlabel("Sample Number")
plt.ylabel("Acceleration (g)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Figure 2: Posture Angles (Raw vs Clean Pitch)
plt.figure(figsize=(12, 6))
plt.plot(df['pitch_raw'], label='Raw Pitch (Noisy)', color='gray', alpha=0.4)
plt.plot(df['pitch_clean'], label='Filtered Pitch (Stable)', color='red', linewidth=2.5)
plt.title("Step 2: Posture Angle Estimation (Filtered)")
plt.xlabel("Sample Number")
plt.ylabel("Pitch Angle (Degrees)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Figure 3: Fatigue Detection (Variance)
plt.figure(figsize=(12, 6))
plt.plot(df['pitch_std'], label='Postural Instability (Fidgeting)', color='purple', linewidth=2)
plt.title("Step 3: Fatigue Detection (Micro-movements over Time)")
plt.xlabel("Sample Number")
plt.ylabel("Standard Deviation (Degrees)")
plt.axhline(y=0.5, color='green', linestyle='--', label='Resting Threshold')
plt.axhline(y=2.0, color='orange', linestyle='--', label='Fatigue Warning')
plt.legend()
plt.grid(True)
plt.show()

# Figure 4: Histogram (Distribution)
plt.figure(figsize=(10, 6))
sns.histplot(df['pitch_clean'], kde=True, color='green', bins=30)
plt.title("Statistical Distribution of Posture Angles")
plt.xlabel("Pitch Angle (Degrees)")
plt.ylabel("Frequency (Count)")
plt.axvline(df['pitch_clean'].mean(), color='k', linestyle='--', label=f"Mean: {df['pitch_clean'].mean():.1f}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Figure 5: 3D Projection (Accel X vs Y vs Z)
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(df['ax_filt'], df['ay_filt'], df['az_filt'], 
                     c=df['pitch_std'], cmap='coolwarm', alpha=0.6)

ax.set_xlabel('Accel X (g)')
ax.set_ylabel('Accel Y (g)')
ax.set_zlabel('Accel Z (g)')
ax.set_title('3D Projection of Posture Space\n(Color = Fidgeting Intensity)')

cbar = plt.colorbar(scatter)
cbar.set_label('Movement Intensity (Std Dev)')

plt.show()

