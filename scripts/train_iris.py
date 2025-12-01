"""
train_iris.py

Usage:
    python train_iris.py --data-path data/iris.csv --output-dir .

What this script does:
- Loads data/iris.csv (expects standard Iris headers)
- Splits data into train/test sets
- Builds a machine-learning pipeline (StandardScaler + RandomForest)
- Trains the model
- Evaluates accuracy, F1, ROC AUC, and classification report
- Saves:
    • trained model → models/iris_model.pkl
    • metrics → models/iris_metrics.json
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

# -------------------------------
# Logging setup
# -------------------------------
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# -------------------------------
# Functions
# -------------------------------
def load_data(path: str):
    """
    Load the Iris dataset from CSV.

    Parameters
    ----------
    path : str
        Path to iris CSV file

    Returns
    -------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target labels
    """
    df = pd.read_csv(path)
    if 'species' not in df.columns:
        raise ValueError("Expected column 'species' in CSV")
    X = df.drop(columns=['species'])
    y = df['species']
    return X, y


def train_and_eval(X_train, X_test, y_train, y_test, random_state=42):
    """
    Train a RandomForest classifier and evaluate metrics.

    Returns
    -------
    model : sklearn Pipeline
        Trained pipeline
    metrics : dict
        Accuracy, F1, ROC AUC, classification report
    """
    clf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=100, random_state=random_state)
    )
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    cls_report = classification_report(y_test, y_pred, output_dict=True)

    # ROC AUC (One-vs-Rest)
    lb = LabelBinarizer()
    y_test_bin = lb.fit_transform(y_test)
    try:
        if hasattr(clf, "predict_proba"):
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
    """
    Save model and metrics to disk.

    Parameters
    ----------
    model : sklearn estimator
        Trained model
    metrics : dict
        Evaluation metrics
    output_dir : str
        Directory where models/ will be created

    Returns
    -------
    model_path : Path
    metrics_path : Path
    """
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
    """
    Main workflow: load data, train model, evaluate, save artifacts.
    """
    X, y = load_data(args.data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    model, metrics = train_and_eval(X_train, X_test, y_train, y_test, random_state=args.random_state)
    save_artifacts(model, metrics, args.output_dir)

    logger.info("Training complete. Summary:")
    logger.info(json.dumps({k: v for k, v in metrics.items() if k != 'classification_report'}, indent=2))

# -------------------------------
# Command-line interface
# -------------------------------
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='Train Iris classifier and save model + metrics')

    parser.add_argument('--data-path', type=str,
                        default=r'C:\Users\Selvam Sabarish\Desktop\sabs\project_01\data\iris.csv',
                        help='Path to Iris CSV dataset')
    
    parser.add_argument('--output-dir', type=str,
                        default=r'C:\Users\Selvam Sabarish\Desktop\sabs\project_01',
                        help='Directory where models/ will be created')
    
    parser.add_argument('--test-size', type=float, default=0.2, help='Fraction of data for testing')
    
    parser.add_argument('--random-state', type=int, default=42, help='Reproducibility seed')

    args = parser.parse_args()
    
    print(f"-------------{args}-------------")

    main(args)
