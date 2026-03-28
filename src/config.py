"""
Configuration for XAI + Class Imbalance Experiment
"""
import numpy as np

RANDOM_SEED = 42
N_SEEDS_BASELINE = 5  # seeds for undersampling baseline averaging
TEST_SIZE = 0.2
CV_FOLDS = 5
MIN_MINORITY_SIZE = 50

IMBALANCE_RATIOS = [1, 2, 5, 10, 20, 50, 100]  # majority:minority

DATASETS = {
    "breast_cancer": {"source": "sklearn", "name": "Breast Cancer Wisconsin"},
    "adult": {"source": "openml", "id": 1590, "name": "Adult Income"},
    "german_credit": {"source": "openml", "id": 31, "name": "German Credit"},
    "bank_marketing": {"source": "openml", "id": 1461, "name": "Bank Marketing"},
    "pima_diabetes": {"source": "openml", "id": 37, "name": "Pima Diabetes"},
    "spambase": {"source": "openml", "id": 44, "name": "SpamBase"},
    "electricity": {"source": "openml", "id": 151, "name": "Electricity"},
    "phishing": {"source": "openml", "id": 4534, "name": "Phishing Websites"},
    "thyroid": {"source": "openml", "id": 38, "name": "Thyroid Disease"},
    "oil_spill": {"source": "openml", "id": 311, "name": "Oil Spill"},
}

# Pilot mode: smaller subset for testing
PILOT_DATASETS = ["breast_cancer", "adult", "pima_diabetes"]
PILOT_RATIOS = [1, 5, 20, 100]
PILOT_MODELS = ["xgboost", "logistic_regression"]

MODEL_PARAMS = {
    "xgboost": {
        "n_estimators": [100, 300, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
    },
    "lightgbm": {
        "n_estimators": [100, 300, 500],
        "max_depth": [3, 5, 7, -1],
        "learning_rate": [0.01, 0.05, 0.1],
        "num_leaves": [31, 63, 127],
    },
    "random_forest": {
        "n_estimators": [100, 300, 500],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5, 10],
    },
    "catboost": {
        "iterations": [100, 300, 500],
        "depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
    },
    "logistic_regression": {
        "C": [0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
    },
    "decision_tree": {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_split": [2, 5, 10],
    },
}

MITIGATION_STRATEGIES = [
    "none",
    "smote",
    "adasyn",
    "random_undersampling",
    "class_weight",
    "smote_enn",
]

TOP_K = 5  # for Jaccard Top-K metric
MAX_SHAP_SAMPLES = 1000  # cap SHAP computation to this many test samples
