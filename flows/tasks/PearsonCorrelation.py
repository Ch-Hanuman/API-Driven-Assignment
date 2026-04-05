import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import sys
import os
from scipy import stats

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

#  Load dataset 
df = pd.read_csv(os.path.join(DATA_DIR, 'heart_disease.csv'))
logger.info(f"Dataset loaded. Shape: {df.shape}")

#  Pearson correlation with target ─
target_col    = 'target'
numeric_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
feature_cols  = [c for c in numeric_cols if c != target_col]

logger.info("Pearson Correlation with target ('target'):")
correlations = {}
for col in feature_cols:
    r, p = stats.pearsonr(df[col], df[target_col])
    correlations[col] = {'r': r, 'p_value': p}
    logger.info(f"  {col:<10}  corr_coef={r:+.4f}  sig={p:.2e}")

#  Correlation heatmap ─
corr_matrix = df[numeric_cols].corr()

os.makedirs(OUTPUTS_DIR, exist_ok=True)
fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap( corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, linewidths=0.5, linecolor='white', annot_kws={"size": 8}, ax=ax
)
ax.set_title('Pearson Correlation Heatmap — Heart Disease Features', fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, 'correlation_heatmap.png'))
logger.info("Saved: correlation_heatmap.png")
plt.close()