# Student Dropout Prediction with Conformal Prediction

This repository contains the code for the paper: **"Quantifying Predictive Uncertainty in Student Academic Outcomes: A Conformal Prediction Framework"** .

We use machine learning + conformal prediction to predict student dropout, enrollment, and graduation—while also quantifying how much we can trust each prediction.

---

## What This Project Does

- Trains **6 ML models** (Logistic Regression, SVM, Neural Network, Random Forest, XGBoost, LightGBM)
- Uses **Boruta + Lasso** for feature selection
- Applies **split-conformal prediction** to give prediction sets with coverage guarantees
- Generates **publication-ready figures** (SHAP, ROC curves, coverage/set-size plots)

---

## Dataset

We use the **Predict Students' Dropout and Academic Success** dataset from UCI.

- **4,424** students
- **36** features (demographic, socioeconomic, academic, macroeconomic)
- **Target:** `Graduate`, `Enrolled`, or `Dropout`

---

## Quick Start

### Run on Google Colab (Recommended)

Open the notebook in Colab and run all cells. Everything installs automatically.

### Run Locally

```bash
git clone https://github.com/Nahin277/CP_Project_Graduate.git
cd CP_Project_Graduate
pip install -r requirements.txt
python scripts/pipeline.py
```
### Dependencies

- Python ≥ 3.8
- numpy, pandas, scikit-learn
- xgboost, lightgbm
- matplotlib, seaborn, shap
- boruta

Full list in `requirements.txt`.

---

## Contact

Open an issue or email: [sabbirahmadnahin@gmail.com](mailto:sabbirahmadnahin@gmail.com)

---

## License

MIT License – see [LICENSE](LICENSE) file.
