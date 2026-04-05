import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys
import os
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

# Load dataset
df = pd.read_csv(os.path.join(DATA_DIR, 'heart_disease.csv'))
logger.info(f"Dataset loaded. Shape: {df.shape}\n")

# Age binning 
df['age_bin'] = pd.cut(
    df['age'],
    bins=[0, 40, 50, 60, 70, 120],
    labels=['<40', '40-50', '50-60', '60-70', '70+']
)
logger.info(f"Age bin distribution:\n{df['age_bin'].value_counts().sort_index()}\n")

# Max Heart Rate (thalach) binning
df['thalach_bin'] = pd.cut(
    df['thalach'],
    bins=[0, 100, 130, 160, 210],
    labels=['<100 (Low)', '100-130 (Moderate)', '130-160 (Normal)', '>160 (High)']
)
logger.info(f"thalach bin distribution:\n{df['thalach_bin'].value_counts().sort_index()}\n")

# Cholesterol binning
df['chol_bin'] = pd.cut(
    df['chol'],
    bins=[0, 200, 240, 280, 600],
    labels=['<200 (Desirable)', '200-240 (Borderline)', '240-280 (High)', '>280 (Very High)']
)
logger.info(f"Cholesterol bin distribution:\n{df['chol_bin'].value_counts().sort_index()}\n")

# ST Depression (oldpeak) binning
df['oldpeak_bin'] = pd.cut(
    df['oldpeak'],
    bins=[-0.1, 0.5, 1.5, 3.0, 10.0],
    labels=['Minimal (<0.5)', 'Mild (0.5-1.5)', 'Moderate (1.5-3.0)', 'Severe (>3.0)']
)
logger.info(f"oldpeak bin distribution:\n{df['oldpeak_bin'].value_counts().sort_index()}\n")

# Categorical Encoding 
# Binary Nominal: gender (0 = Female, 1 = Male)
gender_map = {0: 'Female', 1: 'Male'}
logger.info("Encoding: 'gender'  ->  Binary (0-1)")
for code, label in gender_map.items():
    count = (df['gender'] == code).sum()
    logger.info(f"  {code} = {label:<22}  Total={count}")
print()
df['gender_encoded'] = df['gender'].map(gender_map)

# Multi-class Nominal: cp (chest pain type)
cp_map  = {0: 'Typical angina', 1: 'Atypical angina', 2: 'Non-anginal pain', 3: 'Asymptomatic'}
logger.info("Encoding: 'cp (Chest Pain)'  ->  Nominal (0-3)")
for code, label in cp_map.items():
    count = (df['cp'] == code).sum()
    logger.info(f"  {code} = {label:<22}  Total={count}")
print()
df['cp_encoded'] = df['cp'].map(cp_map)

# Ordinal: thal (thalassemia type)
thal_map = {0: 'Normal (0)', 1: 'Fixed defect (1)', 2: 'Normal (2)', 3: 'Reversible defect (3)'}
logger.info("Encoding: 'thal (Thalassemia)'  ->  Ordinal (0-3)")
for code, label in thal_map.items():
    count = (df['thal'] == code).sum()
    logger.info(f"  {code} = {label:<25}  Total={count}")
print()
df['thal_encoded'] = df['thal'].map(thal_map)

# Ordinal: restecg (resting ECG results)
restecg_map = {0: 'Normal', 1: 'ST-T abnormality', 2: 'LV hypertrophy'}
logger.info("Encoding: 'restecg (Resting ECG)'  ->  Ordinal (0-2)")
for code, label in restecg_map.items():
    count = (df['restecg'] == code).sum()
    logger.info(f"  {code} = {label:<22}  Total={count}")
print()
df['restecg_encoded'] = df['restecg'].map(restecg_map)

logger.info("Added human-readable encoded columns: gender_encoded, cp_encoded, thal_encoded, restecg_encoded")

# Save processed dataset
os.makedirs(DATA_DIR, exist_ok=True)
df.to_csv(os.path.join(DATA_DIR, 'heart_disease_processed.csv'), index=False)
logger.info("Saved: heart_disease_processed.csv")

# Visualize binning analysis
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
bin_cols = ['age_bin', 'thalach_bin', 'chol_bin', 'oldpeak_bin']
titles   = ['Age Groups', 'Max Heart Rate Groups', 'Cholesterol Groups', 'ST Depression Groups']
colors   = ['#3498db', '#e67e22', '#9b59b6', '#1abc9c']

target_col = 'target'
for i, (col, title, color) in enumerate(zip(bin_cols, titles, colors)):
    ax = axes[i]
    group = df.groupby(col, observed=True)[target_col].agg(['sum', 'count'])
    group['rate'] = group['sum'] / group['count'] * 100
    bars = ax.bar(range(len(group)), group['rate'], color=color, alpha=0.8, edgecolor='white', linewidth=1.2)
    for bar, rate in zip(bars, group['rate']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{rate:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(group)))
    ax.set_xticklabels(group.index.tolist(), rotation=15, ha='right', fontsize=8)
    ax.set_title(f'Heart Disease Rate by {title}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Disease Rate (%)')
    ax.set_ylim(0, 100)

plt.suptitle('Binning Analysis - Heart Disease Risk by Feature Groups', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, 'binning_analysis.png'))
logger.info("Saved: binning_analysis.png")
plt.close()