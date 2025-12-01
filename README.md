# MLOps Project - Train Iris — Trainer's Notion Notes

---

# 

> Purpose: A self-explanatory guide for trainees to run, understand, and extend the train_iris.py workflow in the mlops-project.
> 

---

## Quick overview

This document contains:

- a concise explanation of the training pipeline
- `requirements.txt` and shell commands (bash cells)
- the full `train_iris.py` script (Python code cell)
- a Jupyter-style notebook snippet showing step-by-step execution and visualization (Python code cells)
- optional variant: load Iris from `seaborn` instead of CSV
- Git commands to commit & push

> Note: The project layout expected is:
> 

```
mlops-project/
├── data/
├── models/
├── notebooks/
├── scripts/
├── src/
├── config/
└── README.md

```

---

## requirements.txt (code cell)

```
# requirements.txt
pandas
numpy
scikit-learn
joblib
seaborn

# optional logging helper
loguru

```

---

## Bash / shell cells — setup & run

```bash
# 1. create virtual env (recommended)
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
.\.venv\Scripts\activate  # Windows PowerShell

# 2. install deps
pip install -r requirements.txt

# 3. run training (script uses --data-path by default, but you can omit if using seaborn)
python train_iris.py --output-dir .

# 4. view produced artifacts
ls models/
# should show: iris_model.pkl, iris_metrics.json

# 5. git push (commit & push to GitHub)
git add .
git commit -m "Add Iris training script and README"
git branch -M main
git remote add origin https://github.com/sabsdrive01/mlops-project.git
git push -u origin main

```

---

## Full script: `train_iris.py` (Python code cell)

```python
# train_iris.py
"""
Train script for Iris dataset.
Usage:
    python train_iris.py --data-path data/iris.csv --output-dir .

What it does:
- loads dataset
- builds pipeline: StandardScaler + RandomForest
- trains and evaluates (accuracy, macro F1, ROC AUC OVR, classification report)
- saves model and metrics into models/
"""

import argparse
import json
from pathlib import Path
import logging

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_auc_score
import joblib

# Logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def load_data(path: str):
    # CSV-loading version (keeps backward compatibility)
    df = pd.read_csv(path)
    if 'species' not in df.columns:
        raise ValueError("Expected column 'species' in CSV")
    X = df.drop(columns=['species'])
    y = df['species']
    return X, y

def train_and_eval(X_train, X_test, y_train, y_test, random_state=42):
    clf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=100, random_state=random_state)
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    cls_report = classification_report(y_test, y_pred, output_dict=True)

    lb = LabelBinarizer()
    y_test_bin = lb.fit_transform(y_test)
    try:
        if hasattr(clf, 'predict_proba'):
            y_proba = clf.predict_proba(X_test)
            if isinstance(y_proba, list):
                y_proba = np.vstack([p[:, 1] if p.shape[1] > 1 else p for p in y_proba]).T
        else:
            y_proba = clf.decision_function(X_test)
        roc_auc_ovr = roc_auc_score(y_test_bin, y_proba, average='macro', multi_class='ovr')
    except Exception as e:
        logger.warning(f"Could not compute ROC AUC: {e}")
        roc_auc_ovr = None

    metrics = {
        'accuracy': float(acc),
        'f1_macro': float(f1_macro),
        'roc_auc_ovr': float(roc_auc_ovr) if roc_auc_ovr is not None else None,
        'classification_report': cls_report
    }
    return clf, metrics

def save_artifacts(model, metrics: dict, output_dir: str):
    out_models = Path(output_dir) / 'models'
    out_models.mkdir(parents=True, exist_ok=True)

    model_path = out_models / 'iris_model.pkl'
    metrics_path = out_models / 'iris_metrics.json'

    joblib.dump(model, model_path)
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Saved model to: {model_path}")
    logger.info(f"Saved metrics to: {metrics_path}")
    return model_path, metrics_path

def main(args):
    X, y = load_data(args.data_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)

    model, metrics = train_and_eval(X_train, X_test, y_train, y_test, random_state=args.random_state)
    save_artifacts(model, metrics, args.output_dir)

    logger.info('Training complete. Summary:')
    logger.info(json.dumps({k: v for k, v in metrics.items() if k != 'classification_report'}, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Iris classifier and save model + metrics')
    parser.add_argument('--data-path', type=str, default='data/iris.csv', help='Path to iris.csv')
    parser.add_argument('--output-dir', type=str, default='.', help='Project root to write models/iris_model.pkl')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    main(args)

```

---

## Alternative: Load from `seaborn` (no CSV required)

If you prefer not to keep a CSV, replace the `load_data` function with this version:

```python
import seaborn as sns

def load_data(_path: str = None):
    df = sns.load_dataset('iris')
    # seaborn iris uses column 'species' and float features
    X = df.drop(columns=['species'])
    y = df['species']
    return X, y

```

When using this, you can run:

```bash
python train_iris.py --output-dir .

```

(we keep `--data-path` for backward compatibility)

---

## Jupyter Notebook style step-by-step (Python cells)

### 1) Setup cell

```python
# install in notebook (only if needed)
# !pip install -r requirements.txt

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

# load
# df = pd.read_csv('data/iris.csv')   # if using CSV
df = sns.load_dataset('iris')
df.head()

```

### 2) Train cell

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

X = df.drop(columns=['species'])
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

clf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=42))
clf.fit(X_train, y_train)

```

### 3) Evaluate cell

```python
from sklearn.metrics import accuracy_score, f1_score, classification_report

y_pred = clf.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('F1 (macro):', f1_score(y_test, y_pred, average='macro'))
print(classification_report(y_test, y_pred))

```

### 4) Save model cell

```python
import joblib
joblib.dump(clf, 'models/iris_model.pkl')

```

---

## Explanations for trainees (short & clear)

- **Pipeline**: `StandardScaler` normalizes features (important for many models). `RandomForest` is a robust baseline that rarely requires heavy tuning.
- **Metrics**:
    - *Accuracy* — overall fraction correct.
    - *Macro F1* — average of F1 per class (useful when class sizes differ).
    - *ROC AUC (OvR)* — measures ranking quality; for multiclass we use one-vs-rest.
- **Artifacts**: `iris_model.pkl` is a serialized sklearn pipeline. `iris_metrics.json` holds numeric results and the full classification report.
- **Reproducibility**: pass `-random-state` to fix randomness and get reproducible splits and model randomness.

---

## Suggested trainee exercises

1. Replace `RandomForest` with `LogisticRegression` and compare metrics.
2. Add a small grid-search for `n_estimators` and `max_depth` and report best params.
3. Plot confusion matrix and per-class ROC curves (one-vs-rest).
4. Implement a small GitHub Actions workflow that runs `python train_iris.py` on push and uploads `iris_metrics.json` as an artifact.

---

## Quick Troubleshooting

- If you get `ModuleNotFoundError`, ensure virtualenv is activated and `pip install -r requirements.txt` completed.
- If `models/` is not created, check write permissions for `-output-dir`.

---