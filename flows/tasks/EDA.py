import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import sys
import os
from sklearn.ensemble import RandomForestClassifier

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

################### Load processed data (output of Binning.py) ###################
df = pd.read_csv(os.path.join(DATA_DIR, 'heart_disease_processed.csv'))
logger.info(f"Processed dataset loaded. Shape: {df.shape}\n")
TARGET   = 'target'
FEATURES = ['age', 'thalach', 'oldpeak', 'chol', 'trestbps', 'ca']
ALL_NUM = [c for c in df.columns if c != TARGET and 'bin' not in c.lower() and df[c].dtype in [np.float64, np.int64, int, float]]



################### Bivariate: violin plots — features vs target ###################
logger.info("Generating bivariate violin plots...")
n = len(FEATURES)
ncols = 3
nrows = (n + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows))
axes = axes.flatten()

for i, col in enumerate(FEATURES[:n]):
    ax = axes[i]
    data_0 = df[df[TARGET] == 0][col].values
    data_1 = df[df[TARGET] == 1][col].values
    vp = ax.violinplot([data_0, data_1], positions=[0, 1], showmedians=True, showextrema=False)
    vp['cmedians'].set_color('white')
    vp['cmedians'].set_linewidth(2)
    for body, color in zip(vp['bodies'], ['#2ecc71', '#e74c3c']):
        body.set_facecolor(color)
        body.set_alpha(0.65)
        body.set_edgecolor('white')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['No Disease (0)', 'Disease (1)'], fontsize=9)
    ax.set_title(col.replace('_', ' ').title(), fontsize=10, fontweight='bold')
    ax.set_ylabel('Feature Value')
    diff = data_1.mean() - data_0.mean()
    ax.text(0.97, 0.97, f'delta={diff:+.3f}', ha='right', va='top', transform=ax.transAxes, fontsize=9, fontweight='bold', color='#e74c3c' if diff > 0 else '#2ecc71', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='grey', alpha=0.8))
    logger.info(f"  {col:<10} mean(Disease) - mean(No Disease) = {diff:+.4f}")

fig.suptitle('Bivariate Analysis — Feature Distributions by Heart Disease Status', fontsize=13, fontweight='bold')
plt.tight_layout()
os.makedirs(OUTPUTS_DIR, exist_ok=True)
plt.savefig(os.path.join(OUTPUTS_DIR, 'bivariate_boxplots.png'))
logger.info("Saved: bivariate_boxplots.png\n")
plt.close()



################### Feature importance via Random Forest ###################
logger.info("Computing feature importance...")
X = df[ALL_NUM]
y = df[TARGET]
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X, y)
imp_df = pd.DataFrame({'Feature': ALL_NUM, 'Importance': rf.feature_importances_}).sort_values('Importance', ascending=False)

logger.info("Feature Importance Ranking (Top 15):")
for _, row in imp_df.head(15).iterrows():
    bar = '#' * int(row['Importance'] * 100)
    logger.info(f"  {row['Feature']:<10} {row['Importance']:.4f}  {bar}")

# Plot top 15 features
top15  = imp_df.head(15).sort_values('Importance', ascending=True)
colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(top15)))

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(top15['Feature'], top15['Importance'], color=colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, top15['Importance']):
    ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f'{val:.4f}', va='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Importance Score (Gini Impurity)')
ax.set_title('Top 15 Feature Importance — Heart Disease Prediction\n(Random Forest)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, 'feature_importance.png'))
logger.info("Saved: feature_importance.png")
plt.close()
