import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load data
df = pd.read_csv(os.path.join(BASE_DIR, 'MASTER_FEATURES_DATA.csv'))

# BALANCE THE DATA BY DOWNSAMPLING THE MAJORITY CLASS (FATIGUE)
print("Original Class Distribution:")
print(df['label'].value_counts())

# Filter out noise classes if present
df = df[~df['label'].isin(['calibrating', 'general_posture'])]

# Find the smallest class size to balance to
min_class_size = df['label'].value_counts().min()
print(f"\nBalancing all classes to {min_class_size} samples each...")

# Create a balanced DataFrame
balanced_df = pd.DataFrame()
for label in df['label'].unique():
    subset = df[df['label'] == label]
    
    resampled_subset = subset.sample(n=min_class_size, random_state=42)
    balanced_df = pd.concat([balanced_df, resampled_subset])

print("\nBalanced Class Distribution:")
print(balanced_df['label'].value_counts())


# 2. SPLIT (Using Balanced Data)
X = balanced_df[['ax_mean', 'ax_std', 'ay_mean', 'ay_std', 'az_mean', 'az_std', 'pitch_mean', 'sma']]
y = balanced_df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. TRAIN
print("\nTraining Balanced Model (Depth=5)...")
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)

# 4. EVALUATE
y_train_pred = rf.predict(X_train)
y_test_pred = rf.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\nTraining Accuracy: {train_acc*100:.2f}%")
print(f"Test Accuracy:     {test_acc*100:.2f}%")

if abs(train_acc - test_acc) < 0.05:
    print(">> GOOD MODEL: Low Overfitting Gap!")
else:
    print(">> WARNING: Gap is large, might be overfitting.")

print("-" * 60)
print("Classification Report:")
print(classification_report(y_test, y_test_pred))
print("-" * 60)

# 5. SAVE
model_path = os.path.join(BASE_DIR, 'src', 'activity_model.pkl')
os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(rf, model_path)

# 6. VISUALIZE
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix(y_test, y_test_pred), annot=True, fmt='d', cmap='Oranges',
            xticklabels=rf.classes_, yticklabels=rf.classes_)
plt.title(f'Balanced Model (Test Acc: {test_acc*100:.1f}%)')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()
