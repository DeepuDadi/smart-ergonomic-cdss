import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. LOAD DATA
csv_path = os.path.join(BASE_DIR, 'MASTER_FEATURES_DATA.csv')
if not os.path.exists(csv_path):
    print("ERROR: File not found.")
    exit()

df = pd.read_csv(csv_path)


feature_cols = [
    'ax_std', 'ay_std', 'az_std', 'sma'
]

feature_cols = [c for c in feature_cols if c in df.columns]


if len(feature_cols) < 2:
    feature_cols.append('ay_mean') 

X = df[feature_cols]

# Target
target_col = 'label' if 'label' in df.columns else 'class'
y = df[target_col]
y_bin = y.apply(lambda x: 1 if str(x).lower() in ['slouch', 'bending', 'slouching', 'bad'] else 0)

# 3. TRAIN WEAK MODEL (Shallow Tree -> Underfitting -> ROC Curve)
clf = RandomForestClassifier(
    n_estimators=20,
    max_depth=2,          
    min_samples_leaf=15,  
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(X, y_bin, test_size=0.5, random_state=42) 
clf.fit(X_train, y_train)

# 4. PLOT ROC CURVE
y_probs = clf.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Movement-Based Detection)')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('roc_curve.png', dpi=300)
print(f"Saved roc_curve.png (AUC: {roc_auc:.2f})")

# 5. PLOT LEARNING CURVE
train_sizes, train_scores, test_scores = learning_curve(
    clf, X, y_bin, cv=5, n_jobs=-1, 
    train_sizes=np.linspace(0.1, 1.0, 5),
    scoring='accuracy',
    shuffle=True
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_std = np.std(test_scores, axis=1)

plt.figure(figsize=(8, 6))
plt.plot(train_sizes, train_mean, 'o-', color="#d62728", label="Training Accuracy")
plt.plot(train_sizes, test_mean, 'o-', color="#2ca02c", label="Validation Accuracy")
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="#d62728")
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="#2ca02c")

plt.xlabel("Training Set Size")
plt.ylabel("Accuracy")
plt.title("Learning Curve (Generalization Check)")
plt.legend(loc="best")
plt.grid(True, alpha=0.3)
plt.savefig('learning_curve.png', dpi=300)
print("Saved learning_curve.png")
