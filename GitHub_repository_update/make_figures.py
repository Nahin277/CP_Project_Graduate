#!/usr/bin/env python3
"""Figures 2-7 and summary tables from the outputs of cp_pipeline.py (single run)."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'DejaVu Sans'
from sklearn.metrics import roc_curve, roc_auc_score
import joblib

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures'
os.makedirs(OUT, exist_ok=True)
MODELS = ['Logistic Regression', 'SVM', 'Neural Network', 'Random Forest', 'XGBoost', 'LightGBM']
COLORS = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
CONF = ['99%', '95%', '90%']
CCOL = ['#2c3e50', '#3498db', '#1abc9c']

# ------------------------------------------------------------------ ROC curves (Figures 2 and 3)
def roc_figure(task, fname, xlabel, ylabel):
    pred = json.load(open(f'{RES}/{task}_predictions.json'))
    pm = pd.read_csv(f'{RES}/{task}_point_metrics_by_split.csv')
    grid = np.linspace(0, 1, 101)
    plt.figure(figsize=(10, 8))
    for name, col in zip(MODELS, COLORS):
        tprs = []
        for seed, sp in pred['splits'].items():
            y = np.array(sp['y_test']); p = np.array(sp['models'][name]['p_test'])
            if p.shape[1] == 2:
                f, t, _ = roc_curve(y, p[:, 1])
                tpr = np.interp(grid, f, t)
            else:   # macro-average of one-vs-rest curves
                tpr = np.mean([np.interp(grid, *roc_curve(y == k, p[:, k])[:2]) for k in range(p.shape[1])], axis=0)
            tpr[0] = 0.0
            tprs.append(tpr)
        tprs = np.array(tprs); m, s = tprs.mean(0), tprs.std(0, ddof=1)
        auc = pm[pm.model == name].roc_auc
        plt.plot(grid, m, color=col, lw=2, label=f'{name} (mean AUC = {auc.mean():.3f} ± {auc.std(ddof=1):.3f})')
        plt.fill_between(grid, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=col, alpha=0.15)
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random (AUC = 0.5)')
    plt.xlabel(xlabel, fontsize=14); plt.ylabel(ylabel, fontsize=14)
    plt.legend(loc='lower right', fontsize=10); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f'{OUT}/{fname}', dpi=300); plt.close()

roc_figure('2class', 'Figure_2.png', 'False Positive Rate', 'True Positive Rate')
roc_figure('3class', 'Figure_3.png', 'False Positive Rate (macro-average)', 'True Positive Rate (macro-average)')

# ------------------------------------------------------------------ Figure 4: conformal results, 4 sub-panels
def agg(task):
    c = pd.read_csv(f'{RES}/{task}_conformal_by_split.csv')
    return c.groupby(['model', 'confidence']).agg(cov_m=('coverage', 'mean'), cov_s=('coverage', lambda v: v.std(ddof=1)),
                                                  size_m=('set_size', 'mean'), size_s=('set_size', lambda v: v.std(ddof=1)))
A2, A3 = agg('2class'), agg('3class')
fig, axes = plt.subplots(2, 2, figsize=(16, 12.5))
panels = [(axes[0, 0], A2, 'cov', '(a)'), (axes[0, 1], A3, 'cov', '(b)'),
          (axes[1, 0], A2, 'size', '(c)'), (axes[1, 1], A3, 'size', '(d)')]
x = np.arange(len(MODELS)); w = 0.25
for ax, A, kind, lab in panels:
    for i, conf in enumerate(CONF):
        vals = np.array([A.loc[(m, conf), f'{kind}_m'] for m in MODELS])
        sds = np.array([A.loc[(m, conf), f'{kind}_s'] for m in MODELS])
        ax.bar(x + (i - 1) * w, vals, w, yerr=sds, capsize=3, label=f'{conf} nominal level' if kind == 'cov' else conf,
               color=CCOL[i], edgecolor='black', linewidth=0.5, alpha=0.85, error_kw={'ecolor': 'black', 'linewidth': 1})
        off = 0.002 if kind == 'cov' else 0.02
        for xx, v, s in zip(x + (i - 1) * w, vals, sds):
            ax.text(xx, v + s + off, f'{v:.3f}' if kind == 'cov' else f'{v:.2f}', ha='center', va='bottom',
                    fontsize=8, rotation=90)
    if kind == 'cov':
        for nl in (0.99, 0.95, 0.90):
            ax.axhline(nl, color='black', ls='--', lw=1.3, alpha=0.5)
        ax.set_ylim(0.85, 1.03); ax.set_ylabel('Empirical Coverage', fontsize=13)
    else:
        top = max(A['size_m'] + A['size_s'])
        ax.set_ylim(0.8, top + (0.35 if A is A2 else 0.45)); ax.set_ylabel('Average Set Size', fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels(MODELS, rotation=15, ha='right', fontsize=10)
    ax.set_xlabel('Model', fontsize=13); ax.grid(True, alpha=0.3, axis='y')
    ax.set_title(lab, fontsize=16, loc='left', fontweight='bold')
h, l = axes[1, 0].get_legend_handles_labels()
h.append(plt.Line2D([0], [0], color='black', ls='--', lw=1.3, alpha=0.5)); l.append('Nominal coverage level')
fig.legend(h, ['99% nominal coverage', '95% nominal coverage', '90% nominal coverage', 'Nominal coverage (dashed line)'],
           loc='upper center', ncol=4, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3)
fig.savefig(f'{OUT}/Figure_4.png', dpi=300); plt.close(fig)

# ------------------------------------------------------------------ SHAP figures
import shap
pretty = lambda n: n
b = joblib.load(f'{RES}/2class_RandomForest_seed42.joblib')
Xte = b['prep'].transform(b['X_test'])
Xdf = pd.DataFrame(Xte, columns=b['feature_names'])
ex = shap.TreeExplainer(b['model'])
sv = ex.shap_values(Xdf)
if isinstance(sv, list): sv = sv[1]
if sv.ndim == 3: sv = sv[:, :, 1]   # contribution to P(Dropout)
plt.figure()
shap.summary_plot(sv, Xdf, show=False, plot_size=(12, 8), max_display=20)
plt.xlabel('SHAP value (impact on P(Dropout))', fontsize=13)
plt.tight_layout(); plt.savefig(f'{OUT}/Figure_5.png', dpi=300, bbox_inches='tight'); plt.close('all')
mean_abs_2 = pd.Series(np.abs(sv).mean(0), index=b['feature_names']).sort_values(ascending=False)
mean_abs_2.to_csv(f'{RES}/shap_mean_abs_2class_RF.csv')

r = joblib.load(f'{RES}/3class_RandomForest_seed42.joblib')
Xte3 = pd.DataFrame(r['prep'].transform(r['X_test']), columns=r['feature_names'])
ex3 = shap.TreeExplainer(r['model'])
sv3 = ex3.shap_values(Xte3)
if isinstance(sv3, list): sv3 = np.stack(sv3, axis=-1)
fig = plt.figure(figsize=(24, 9))
rows = {}
for k, lab in enumerate(r['labels']):
    ax = fig.add_subplot(1, 3, k + 1)
    e = shap.Explanation(values=sv3[:, :, k], base_values=np.full(len(Xte3), ex3.expected_value[k]),
                         data=Xte3.values, feature_names=r['feature_names'])
    shap.plots.beeswarm(e, max_display=12, show=False, ax=ax, plot_size=None, color_bar=(k == 2))
    ax.set_title(f'({"abc"[k]}) {lab}', fontsize=16, loc='left', fontweight='bold')
    ax.set_xlabel(f'SHAP value (impact on P({lab}))', fontsize=12)
    rows[lab] = pd.Series(np.abs(sv3[:, :, k]).mean(0), index=r['feature_names'])
plt.tight_layout(); fig.savefig(f'{OUT}/Figure_6.png', dpi=300, bbox_inches='tight'); plt.close('all')
pd.DataFrame(rows).sort_values('Dropout', ascending=False).to_csv(f'{RES}/shap_mean_abs_3class_RF_by_class.csv')

# Random Forest impurity-based importance (Figure 7)
imp = pd.Series(b['model'].feature_importances_, index=b['feature_names']).sort_values(ascending=False)[:20]
fig, ax = plt.subplots(figsize=(12, 8))
ax.barh(imp.index, imp.values, color='steelblue', edgecolor='black', linewidth=0.5)
ax.set_xlabel('Feature importance (mean decrease in impurity, Random Forest)', fontsize=14); ax.invert_yaxis()
plt.tight_layout(); plt.savefig(f'{OUT}/Figure_7.png', dpi=300); plt.close()
imp.to_csv(f'{RES}/rf_impurity_importance_2class.csv')
print('figures done')
