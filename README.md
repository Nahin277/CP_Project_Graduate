```markdown
# Student Dropout Prediction with Conformal Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

This repository contains the complete code and results for the research paper:

**"Predicting Student Dropout and Academic Success with Machine Learning and Conformal Prediction"**

The project demonstrates how to:

- Build and evaluate machine learning models (Logistic Regression, SVM, Neural Network, Random Forest, XGBoost, LightGBM) for predicting student dropout and academic success.
- Quantify prediction uncertainty using **split‑conformal prediction** with repeated random splits to obtain robust error bars.
- Use feature selection (Boruta and Lasso) to identify the most influential predictors.
- Generate publication‑ready figures (SHAP summaries, feature importance, conformal coverage/set‑size plots with error bars).

---

## 📁 Repository Structure

```
.
├── data/
│   └── data.csv                            # Raw dataset (download automatically)
├── notebooks/
│   └── CP_Project_Graduate.ipynb           # Complete Colab notebook
├── scripts/
│   └── pipeline.py                         # Standalone Python script (optional)
├── results/
│   ├── baseline_2class.csv                 # Baseline metrics for binary classification
│   ├── baseline_3class.csv                 # Baseline metrics for multiclass classification
│   ├── conformal_aggregated.csv            # Conformal prediction metrics (mean & std)
│   └── figures/                            # All generated figures
│       ├── shap_summary_2class.png
│       ├── shap_summary_3class.png
│       ├── feature_selection_importance_2class.png
│       ├── feature_selection_counts.png
│       ├── conformal_coverage_errorbars.png
│       └── conformal_setsize_errorbars.png
├── README.md                               # This file
└── LICENSE                                 # MIT License
```

---

## 📊 Dataset

We use the **Predict Students' Dropout and Academic Success** dataset from the UCI Machine Learning Repository ([link](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)).

- **4,424** student records
- **36** features (demographic, socioeconomic, macroeconomic, and academic performance)
- **Target:** `Graduate`, `Enrolled`, or `Dropout`

Preprocessing includes:
- Domain recoding of categorical variables (e.g., qualifications, occupations)
- Imputation of missing values (median/mode)
- Feature engineering (e.g., average grade, approval rate, financial stress)
- Standard scaling (for linear models) and ordinal encoding (for tree‑based models)

---

## 🧠 Methodology

### Models
Six classifiers are trained and evaluated:
- Logistic Regression
- Support Vector Machine (SVM) with RBF kernel
- Neural Network (MLP)
- Random Forest
- XGBoost
- LightGBM

### Feature Selection
- **Boruta** (Random Forest based) – identifies all relevant features.
- **Lasso** (L1‑regularized logistic regression) – selects features with non‑zero coefficients.

### Evaluation
- **Baseline metrics** – accuracy, balanced accuracy, F1‑macro, ROC‑AUC, log loss (single split).
- **Conformal Prediction** – split‑conformal with repeated random splits (N=5) to compute:
  - Empirical coverage
  - Average prediction set size
  - Singleton rate
  - Point accuracy
  - Standard deviations for error bars

### Visualisation
- SHAP summary plots for the best models (LightGBM for 2‑class, Random Forest for 3‑class).
- Feature importance bars colored by selection status.
- Calibration and efficiency plots with error bars.
- Feature selection count bar chart.

---

## 📈 Results Summary

### Best Models
| Target        | Best Model      | Accuracy | F1‑macro | ROC‑AUC |
|---------------|-----------------|----------|----------|---------|
| 2‑class (Graduate vs Dropout) | LightGBM | 0.9028 | 0.8959 | 0.9321 |
| 3‑class (Graduate, Enrolled, Dropout) | Random Forest | 0.8072 | 0.7354 | 0.9189 |

### Conformal Prediction (95% confidence)
| Target        | Model      | Coverage (mean ± std) | Avg. Set Size |
|---------------|------------|------------------------|---------------|
| 2‑class       | LightGBM   | 0.932 ± 0.003          | 1.10 ± 0.01   |
| 3‑class       | Random Forest | 0.962 ± 0.005       | 1.85 ± 0.02   |

*(Detailed results can be found in the CSV files.)*

---

## 🚀 Usage

### Option 1: Run the Colab Notebook (Recommended)
1. Open the notebook [`CP_Project_Graduate.ipynb`](notebooks/CP_Project_Graduate.ipynb) in Google Colab.
2. Execute all cells – it will automatically install dependencies, download the dataset, run the pipeline, and generate all results and figures.
3. The figures and CSV files will be saved to your Google Drive (you will be prompted to mount).

### Option 2: Run Locally
```bash
# Clone the repository
git clone https://github.com/Nahin277/CP_Project_Graduate.git
cd CP_Project_Graduate

# Install dependencies
pip install -r requirements.txt   # (create one if needed)

# Run the pipeline script
python scripts/pipeline.py
```

### Dependencies
- Python ≥ 3.8
- numpy, pandas, matplotlib, seaborn
- scikit‑learn
- xgboost, lightgbm
- shap
- boruta
- (full list in `requirements.txt`)

---

## 📝 Citation

If you use this code or the results in your research, please cite our paper:

```bibtex
@article{your-paper,
  title={Predicting Student Dropout and Academic Success with Machine Learning and Conformal Prediction},
  author={Your Name and Co-authors},
  journal={Journal Name},
  year={2025},
  doi={...}
}
```

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests for improvements.

---

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---

## 📧 Contact

For any questions, please open an issue or contact [your.email@example.com](mailto:your.email@example.com).
```
