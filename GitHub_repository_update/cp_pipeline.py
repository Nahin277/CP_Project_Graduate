#!/usr/bin/env python3
# =============================================================================
# Quantifying Predictive Uncertainty in Student Academic Outcomes Using
# Conformal Prediction -- complete, leakage-free reproduction pipeline.
#
# For every repeated split (seeds 42-46) and every outcome formulation:
#   1. stratified 70/15/15 train / calibration / test split
#   2. redundancy filter (|r| >= 0.80 between 1st- and 2nd-semester
#      counterparts, computed on the training set)
#   3. preprocessing fitted on the training set only
#   4. Boruta + L1-logistic (LASSO) feature selection on the training set only;
#      union of the variables retained by either method
#   5. hyperparameter tuning by stratified 5-fold CV on the training set only
#      (criterion: balanced accuracy), with balanced class/observation weights
#   6. final model fitted on the training set; SVM probabilities obtained by
#      Platt scaling with internal 5-fold CV on the training set only
#   7. split conformal calibration on the calibration set
#      (score s = 1 - p_y(x), finite-sample quantile ceil((m+1)(1-alpha))/m)
#   8. evaluation on the untouched test set
# Usage:  python cp_pipeline.py --data data.csv --out results [--tasks 2class 3class dropout_vs_rest]
# =============================================================================
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, log_loss, recall_score)
from boruta import BorutaPy
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
SEEDS = [42, 43, 44, 45, 46]
ALPHAS = {'99%': 0.01, '95%': 0.05, '90%': 0.10}
MODELS = ['Logistic Regression', 'SVM', 'Neural Network', 'Random Forest', 'XGBoost', 'LightGBM']
SCALED = {'Logistic Regression', 'SVM', 'Neural Network'}
N_JOBS = int(os.environ.get('N_JOBS', '2'))

# ----------------------------------------------------------------------------- data
# Codes follow the UCI "Predict Students' Dropout and Academic Success" variable documentation.
PREV_HIGHER = {2, 3, 4, 5, 6, 39, 40, 42, 43}          # bachelor, degree, master, doctorate, frequency of higher
                                                       # education, technological specialization, professional higher
                                                       # technical course, 1st/2nd-cycle degrees
def recode_previous_qualification(x):
    return 'Higher / Specialized' if x in PREV_HIGHER else 'Secondary or lower'

PAR_BASIC = {11, 19, 26, 29, 30, 35, 36, 37, 38}        # up to 9th year, cannot read/write, basic cycles
PAR_SECONDARY = {1, 9, 10, 12, 13, 14, 18, 20, 22, 25, 27, 31, 33}   # complete/incomplete secondary and equivalent courses
PAR_HIGHER = {2, 3, 4, 5, 6, 39, 40, 41, 42, 43, 44}
def recode_parent_qualification(x):
    if x in PAR_HIGHER: return 'Higher Education'
    if x in PAR_SECONDARY: return 'Secondary Education'
    if x in PAR_BASIC: return 'Basic Education'
    return 'Unknown'                                     # code 34

OCC_WHITE = {1, 2, 3, 4, 112, 114, 121, 122, 123, 124, 125, 131, 132, 134, 135, 141, 143, 144}
OCC_BLUE = {5, 6, 7, 8, 9, 151, 152, 153, 154, 161, 163, 171, 172, 173, 174, 175, 181, 182, 183,
            191, 192, 193, 194, 195}
def recode_parent_occupation(x):
    if x in OCC_WHITE: return 'White Collar / Admin'
    if x in OCC_BLUE: return 'Blue Collar / Services'
    return 'Other / Student'                             # student, armed forces, other situation, blank

def load_data(path):
    df = pd.read_csv(path, sep=';', encoding='utf-8-sig')
    df.columns = df.columns.str.strip().str.replace(r'\s+', ' ', regex=True)
    df = df.rename(columns={'Nacionality': 'Nationality'})
    df['Previous qualification'] = df['Previous qualification'].apply(recode_previous_qualification)
    for c in ["Mother's qualification", "Father's qualification"]:
        df[c] = df[c].apply(recode_parent_qualification)
    for c in ["Mother's occupation", "Father's occupation"]:
        df[c] = df[c].apply(recode_parent_occupation)
    for c in ['Displaced', 'Educational special needs', 'Debtor', 'Tuition fees up to date',
              'Scholarship holder', 'International']:
        df[c] = np.where(df[c] == 1, 'Yes', 'No')
    df['Gender'] = np.where(df['Gender'] == 1, 'Male', 'Female')
    # engineered features (computed before any column is removed)
    s1, s2 = 'Curricular units 1st sem', 'Curricular units 2nd sem'
    df['avg_grade'] = (df[f'{s1} (grade)'] + df[f'{s2} (grade)']) / 2
    df['avg_approved'] = (df[f'{s1} (approved)'] + df[f'{s2} (approved)']) / 2
    enrolled = df[f'{s1} (enrolled)'] + df[f'{s2} (enrolled)']
    approved = df[f'{s1} (approved)'] + df[f'{s2} (approved)']
    df['approval_rate'] = np.where(enrolled > 0, approved / enrolled.replace(0, np.nan), 0.0)
    df['financial_stress'] = (df['Debtor'] == 'Yes').astype(int) + (df['Tuition fees up to date'] == 'No').astype(int)
    # Nationality is redundant with International (International = non-Portuguese nationality);
    # marital status, application mode and course are high-cardinality nominal codes not used.
    df = df.drop(columns=['Nationality', 'Marital status', 'Application mode', 'Course'])
    return df

def task_data(df, task):
    X = df.drop(columns=['Target'])
    y = df['Target']
    if task == '2class':                       # Graduate vs Dropout (Enrolled excluded)
        m = y.isin(['Graduate', 'Dropout'])
        return X[m].reset_index(drop=True), (y[m] == 'Dropout').astype(int).values, ['Graduate', 'Dropout']
    if task == 'dropout_vs_rest':               # Dropout vs non-dropout (all students)
        return X.reset_index(drop=True), (y == 'Dropout').astype(int).values, ['Non-dropout', 'Dropout']
    lab = {'Dropout': 0, 'Enrolled': 1, 'Graduate': 2}
    return X.reset_index(drop=True), y.map(lab).values, ['Dropout', 'Enrolled', 'Graduate']

def redundancy_filter(X_train, thr=0.80):
    drop, info = [], {}
    for k in ['credited', 'enrolled', 'evaluations', 'approved', 'grade', 'without evaluations']:
        a, b = f'Curricular units 1st sem ({k})', f'Curricular units 2nd sem ({k})'
        r = X_train[a].corr(X_train[b])
        info[k] = round(float(r), 3)
        if abs(r) >= thr:
            drop.append(a)
    return drop, info

def column_types(X):
    cat = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    return cat, num

def make_preprocessors(cat, num):
    scaled = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('oh', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))]), cat)])
    tree = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), cat)])
    return scaled, tree

def encoded_to_original(names, cat):
    out = []
    for n in names:
        pre, rest = n.split('__', 1)
        if pre == 'cat':
            for c in sorted(cat, key=len, reverse=True):
                if rest.startswith(c + '_'):
                    rest = c; break
        out.append(rest)
    return out

def select_features(X_train, y_train, seed):
    cat, num = column_types(X_train)
    prep, _ = make_preprocessors(cat, num)
    Z = prep.fit_transform(X_train)
    names = prep.get_feature_names_out()
    orig = encoded_to_original(names, cat)
    rf = RandomForestClassifier(n_jobs=N_JOBS, class_weight='balanced', max_depth=7, random_state=seed)
    bor = BorutaPy(rf, n_estimators='auto', random_state=seed, max_iter=100)
    bor.fit(Z, y_train)
    boruta_sel = sorted({orig[i] for i in range(len(orig)) if bor.support_[i]})
    lasso = LogisticRegressionCV(Cs=10, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                 penalty='l1', solver='liblinear', class_weight='balanced',
                                 scoring='neg_log_loss', max_iter=5000, random_state=seed)
    if len(np.unique(y_train)) > 2:
        from sklearn.multiclass import OneVsRestClassifier
        lasso = OneVsRestClassifier(lasso)
        lasso.fit(Z, y_train)
        coef = np.vstack([e.coef_ for e in lasso.estimators_])
    else:
        lasso.fit(Z, y_train)
        coef = lasso.coef_
    nz = np.any(np.abs(coef) > 1e-10, axis=0)
    lasso_sel = sorted({orig[i] for i in range(len(orig)) if nz[i]})
    union = sorted(set(boruta_sel) | set(lasso_sel))
    return boruta_sel, lasso_sel, union

# ----------------------------------------------------------------------------- models
GRIDS = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'SVM': {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']},
    'Neural Network': {'alpha': [0.0001, 0.001, 0.01]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [5, 10, None]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'num_leaves': [31, 50, 70], 'learning_rate': [0.01, 0.1, 0.2]},
}

def base_model(name, seed, n_classes, probability=True):
    if name == 'Logistic Regression':
        return LogisticRegression(class_weight='balanced', max_iter=5000, random_state=seed)
    if name == 'SVM':
        return SVC(kernel='rbf', class_weight='balanced', probability=probability, random_state=seed)
    if name == 'Neural Network':
        return MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, early_stopping=True, random_state=seed)
    if name == 'Random Forest':
        return RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=1)
    if name == 'XGBoost':
        obj = 'binary:logistic' if n_classes == 2 else 'multi:softprob'
        return xgb.XGBClassifier(objective=obj, eval_metric='logloss' if n_classes == 2 else 'mlogloss',
                                 random_state=seed, n_jobs=1, tree_method='hist')
    if name == 'LightGBM':
        return lgb.LGBMClassifier(class_weight='balanced', random_state=seed, verbose=-1, n_jobs=1)

USES_SAMPLE_WEIGHT = {'XGBoost', 'Neural Network'}   # others use class_weight='balanced'

def tune(name, Z, y, seed, n_classes):
    est = base_model(name, seed, n_classes, probability=False)
    gs = GridSearchCV(est, GRIDS[name], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                      scoring='balanced_accuracy', n_jobs=N_JOBS, refit=False)
    if name in USES_SAMPLE_WEIGHT:
        gs.fit(Z, y, sample_weight=compute_sample_weight('balanced', y))
    else:
        gs.fit(Z, y)
    return gs.best_params_

def fit_final(name, params, Z, y, seed, n_classes):
    m = base_model(name, seed, n_classes, probability=True).set_params(**params)
    if name in USES_SAMPLE_WEIGHT:
        m.fit(Z, y, sample_weight=compute_sample_weight('balanced', y))
    else:
        m.fit(Z, y)
    return m

# ----------------------------------------------------------------------------- conformal
def conformal_threshold(p_cal, y_cal, alpha):
    s = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
    m = len(s)
    k = int(np.ceil((m + 1) * (1 - alpha)))
    if k > m:
        return np.inf
    return np.sort(s)[k - 1]

def conformal_sets(p_test, qhat):
    return (1.0 - p_test) <= qhat + 1e-12      # boolean matrix: class in set

def conformal_metrics(S, y_test, n_classes):
    size = S.sum(1)
    cov = S[np.arange(len(y_test)), y_test]
    single = size == 1
    out = {'coverage': cov.mean(), 'set_size': size.mean(), 'singleton_rate': single.mean(),
           'empty_rate': (size == 0).mean(), 'multi_rate': (size >= 2).mean(),
           'singleton_accuracy': cov[single].mean() if single.any() else np.nan}
    for c in range(n_classes):
        out[f'class_coverage_{c}'] = cov[y_test == c].mean()
        out[f'multi_with_{c}'] = ((size >= 2) & S[:, c]).mean()
    return out

def point_metrics(p, y, n_classes):
    pred = p.argmax(1)
    out = {'accuracy': accuracy_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred),
           'f1_macro': f1_score(y, pred, average='macro'), 'log_loss': log_loss(y, p, labels=list(range(n_classes)))}
    out['roc_auc'] = roc_auc_score(y, p[:, 1]) if n_classes == 2 else roc_auc_score(y, p, multi_class='ovr', average='macro')
    rec = recall_score(y, pred, average=None, labels=list(range(n_classes)))
    for c in range(n_classes):
        out[f'recall_{c}'] = rec[c]
    return out

# ----------------------------------------------------------------------------- main loop
def run(df, task, outdir):
    X, y, labels = task_data(df, task)
    n_classes = len(labels)
    rows_point, rows_cp, sel_rows, hp_rows, preds = [], [], [], [], {}
    for seed in SEEDS:
        t0 = time.time()
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        ca, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
        Xtr, Xca, Xte = X.iloc[tr], X.iloc[ca], X.iloc[te]
        ytr, yca, yte = y[tr], y[ca], y[te]
        drop, corr_info = redundancy_filter(Xtr)
        Xtr, Xca, Xte = Xtr.drop(columns=drop), Xca.drop(columns=drop), Xte.drop(columns=drop)
        bor, las, union = select_features(Xtr, ytr, seed)
        sel_rows.append({'seed': seed, 'dropped_redundant': drop, 'corr': corr_info,
                         'boruta': bor, 'lasso': las, 'union': union})
        Xtr, Xca, Xte = Xtr[union], Xca[union], Xte[union]
        cat, num = column_types(Xtr)
        prep_s, prep_t = make_preprocessors(cat, num)
        Zs = {'tr': prep_s.fit_transform(Xtr), 'ca': prep_s.transform(Xca), 'te': prep_s.transform(Xte)}
        Zt = {'tr': prep_t.fit_transform(Xtr), 'ca': prep_t.transform(Xca), 'te': prep_t.transform(Xte)}
        tree_names = num + cat
        preds[seed] = {'y_cal': yca.tolist(), 'y_test': yte.tolist(), 'test_index': te.tolist(), 'models': {}}
        for name in MODELS:
            Z = Zs if name in SCALED else Zt
            params = tune(name, Z['tr'], ytr, seed, n_classes)
            model = fit_final(name, params, Z['tr'], ytr, seed, n_classes)
            p_cal, p_te = model.predict_proba(Z['ca']), model.predict_proba(Z['te'])
            hp_rows.append({'seed': seed, 'model': name, 'params': json.dumps(params, sort_keys=True)})
            pm = point_metrics(p_te, yte, n_classes)
            rows_point.append({'seed': seed, 'model': name, **pm})
            for conf, a in ALPHAS.items():
                q = conformal_threshold(p_cal, yca, a)
                S = conformal_sets(p_te, q)
                rows_cp.append({'seed': seed, 'model': name, 'confidence': conf, 'qhat': q,
                                **conformal_metrics(S, yte, n_classes)})
            preds[seed]['models'][name] = {'p_cal': np.round(p_cal, 6).tolist(), 'p_test': np.round(p_te, 6).tolist()}
            if seed == SEEDS[0] and name in ('XGBoost', 'LightGBM', 'Random Forest'):
                import joblib
                joblib.dump({'model': model, 'prep': prep_t, 'feature_names': tree_names,
                             'X_test': Xte, 'X_train': Xtr, 'y_test': yte, 'labels': labels, 'cat': cat},
                            os.path.join(outdir, f'{task}_{name.replace(" ", "")}_seed{seed}.joblib'))
        print(f'[{task}] seed {seed} done in {time.time() - t0:.0f}s; union={len(union)}', flush=True)
    pd.DataFrame(rows_point).to_csv(os.path.join(outdir, f'{task}_point_metrics_by_split.csv'), index=False)
    pd.DataFrame(rows_cp).to_csv(os.path.join(outdir, f'{task}_conformal_by_split.csv'), index=False)
    pd.DataFrame(hp_rows).to_csv(os.path.join(outdir, f'{task}_hyperparameters_by_split.csv'), index=False)
    json.dump(sel_rows, open(os.path.join(outdir, f'{task}_feature_selection_by_split.json'), 'w'), indent=1)
    json.dump({'labels': labels, 'splits': preds}, open(os.path.join(outdir, f'{task}_predictions.json'), 'w'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data.csv')
    ap.add_argument('--out', default='results')
    ap.add_argument('--tasks', nargs='+', default=['2class', '3class', 'dropout_vs_rest'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_data(a.data)
    for t in a.tasks:
        run(df, t, a.out)
