# Quantifying Predictive Uncertainty in Student Academic Outcomes Using Conformal Prediction

Code and results for the manuscript submitted to *Discover Education*.
The pipeline predicts student outcomes (Graduate, Enrolled, Dropout) with six machine-learning models
and quantifies the reliability of each prediction with split conformal prediction; SHAP is used for interpretation.

## Repository contents

| File / folder | Description |
|---|---|
| `cp_pipeline.py` | Complete, leakage-controlled analysis pipeline (data recoding, splitting, redundancy filter, Boruta + LASSO feature selection, tuning, model fitting, split conformal prediction, evaluation). |
| `make_figures.py` | Produces Figures 2–7 and the SHAP / importance summaries from the pipeline outputs. |
| `data.csv` | UCI "Predict Students' Dropout and Academic Success" dataset (semicolon-separated). |
| `results/` | Per-split metrics, conformal results, selected hyperparameters, feature-selection sets, and test-set predictions produced by `cp_pipeline.py`. |
| `figures/` | Figures as used in the manuscript. |
| `requirements.txt` | Package versions used to produce the reported results. |
| `Graduate_CP_Project.ipynb` | Earlier exploratory notebook (superseded by `cp_pipeline.py`; kept for transparency). |

## What the pipeline does in each repeated split (seeds 42–46)

1. Stratified 70/15/15 split into training, calibration, and test sets.
2. Redundancy filter on the training set (first-semester features with |r| ≥ 0.80 to their second-semester counterpart are removed).
3. Preprocessing fitted on the training set only (imputation; standardization + one-hot encoding for LR/SVM/NN; ordinal encoding for tree ensembles).
4. Boruta and L1-logistic (LASSO) feature selection on the training set; the union of the selected variables is used.
5. Hyperparameter tuning by stratified 5-fold CV on the training set (balanced accuracy; balanced class/observation weights).
6. Final model fitted on the training set (SVM probabilities by Platt scaling with internal 5-fold CV on the training set).
7. Split conformal calibration on the calibration set: score s = 1 − p̂(y|x), threshold = ⌈(m+1)(1−α)⌉-th smallest score, for α = 0.01, 0.05, 0.10.
8. Evaluation on the untouched test set (accuracy, balanced accuracy, macro-F1, ROC-AUC, log loss, class-wise recall; coverage, set size, singleton / multi-outcome / empty-set rates, class-conditional coverage).

## Reproducing the results

```bash
pip install -r requirements.txt
python cp_pipeline.py --data data.csv --out results          # about 15 minutes on 2 CPU cores
python make_figures.py results figures
```

The three outcome formulations are `2class` (Graduate vs Dropout), `3class` (Graduate, Enrolled, Dropout),
and `dropout_vs_rest` (Dropout vs non-dropout, supplementary analysis). Results are deterministic for the fixed seeds.

## Contact

Kazi Sabbir Ahmad Nahin — sabbirahmadnahin@gmail.com

## License

MIT License.
