import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys
import os
from sklearn.preprocessing import MinMaxScaler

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
logger.info("Dataset loaded successfully.")

logger.info(f"Shape: {df.shape}")
logger.info(f"DataFrame head:\n{df.head()}\n")

# Summary statistics 
logger.info(f"Summary Statistics:\n{df.describe(include='all')}\n")

# Missing values 
logger.info(f"Missing Values:\n{df.isnull().sum()}\n")

# Data types 
logger.info(f"Data Types:\n{df.dtypes}\n")

# Imputation (numeric columns) 
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
imputed = []
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        imputed.append(col)
        logger.info(f"Imputed '{col}' with median={median_val:.4f}")

if not imputed:
    logger.info("No missing values in numeric columns. No imputation needed.\n")

# Normalization (MinMaxScaler) 
# Scale all numeric features to [0, 1] range; target column is excluded.
target_col  = 'target'
scale_cols  = [c for c in numeric_cols if c != target_col]
scaler      = MinMaxScaler()
df_norm     = df.copy()
df_norm[scale_cols] = scaler.fit_transform(df[scale_cols])

logger.info("Normalization applied (MinMaxScaler) to numeric features:")
for col in scale_cols:
    logger.info(
        f"  {col:<10}  original range [{df[col].min():6.2f}, {df[col].max():6.2f}]"
        f"  ->  normalized range [{df_norm[col].min():.4f}, {df_norm[col].max():.4f}]"
    )
print()

# Target distribution ─
target_col = 'target'
logger.info(f"Target Distribution:\n{df[target_col].value_counts()}")
no_disease_pct = (df[target_col] == 0).mean() * 100
disease_pct    = (df[target_col] == 1).mean() * 100
logger.info(f"No Disease: {no_disease_pct:.2f}%  |  Disease: {disease_pct:.2f}%\n")

# Univariate visualizations 
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
counts = df[target_col].value_counts().sort_index()
axes[0].bar(['No Disease (0)', 'Disease (1)'], counts.values, color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=1.5)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 3, f"{v:,}\n({v/len(df)*100:.1f}%)", ha='center', fontsize=11, fontweight='bold')
axes[0].set_title('Target Variable Distribution', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Number of Patients')
axes[0].set_ylim(0, max(counts.values) * 1.25)

# Histogram of age
axes[1].hist(df['age'], bins=30, color='#3498db', edgecolor='white', alpha=0.85)
axes[1].axvline(df['age'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean={df['age'].mean():.1f}")
axes[1].set_title('Patient Age Distribution', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Age (years)')
axes[1].set_ylabel('Frequency')
axes[1].legend()

plt.suptitle('Univariate Analysis - Heart Disease UCI Dataset', fontsize=13, fontweight='bold')
plt.tight_layout()
os.makedirs(OUTPUTS_DIR, exist_ok=True)
plt.savefig(os.path.join(OUTPUTS_DIR, 'univariate_analysis.png'))
logger.info("Saved: univariate_analysis.png")
plt.close()