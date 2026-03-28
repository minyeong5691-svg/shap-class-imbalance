"""
Dataset loading and imbalance manipulation.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings

from .config import RANDOM_SEED, TEST_SIZE, MIN_MINORITY_SIZE, N_SEEDS_BASELINE


def load_dataset(dataset_key: str, dataset_config: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a dataset and return (X, y, feature_names). y is binary {0, 1}."""
    source = dataset_config["source"]

    if source == "sklearn":
        if dataset_key == "breast_cancer":
            data = load_breast_cancer()
            X, y = data.data, data.target
            feature_names = list(data.feature_names)
            # Ensure minority class is labeled 1
            if np.sum(y == 1) > np.sum(y == 0):
                y = 1 - y
            return X, y, feature_names

    elif source == "openml":
        from sklearn.datasets import fetch_openml
        dataset_id = dataset_config["id"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = fetch_openml(data_id=dataset_id, as_frame=True, parser="auto")

        df = data.data.copy()
        y_raw = data.target.copy()

        # Encode target to binary {0, 1}
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))

        # Encode categorical features
        for col in df.select_dtypes(include=["category", "object"]).columns:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        # Convert to numeric (categorical already encoded above)
        df = df.apply(pd.to_numeric, errors="coerce")

        X = df.values.astype(np.float64)
        feature_names = list(df.columns)

        # Ensure minority class is labeled 1
        if np.sum(y == 1) > np.sum(y == 0):
            y = 1 - y

        return X, y, feature_names

    raise ValueError(f"Unknown source: {source}")


def create_balanced_baseline(
    X: np.ndarray, y: np.ndarray, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Create a balanced (1:1) dataset by undersampling the larger class."""
    rng = np.random.RandomState(seed)
    idx_class0 = np.where(y == 0)[0]
    idx_class1 = np.where(y == 1)[0]

    # Undersample the larger class to match the smaller class
    if len(idx_class0) > len(idx_class1):
        n_target = len(idx_class1)
        sampled = rng.choice(idx_class0, size=n_target, replace=False)
        idx_balanced = np.concatenate([idx_class1, sampled])
    else:
        n_target = len(idx_class0)
        sampled = rng.choice(idx_class1, size=n_target, replace=False)
        idx_balanced = np.concatenate([idx_class0, sampled])

    rng.shuffle(idx_balanced)
    return X[idx_balanced], y[idx_balanced]


def create_imbalanced_dataset(
    X: np.ndarray,
    y: np.ndarray,
    target_ratio: int,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Create an imbalanced dataset with target majority:minority ratio.
    Returns None if minimum minority size constraint cannot be met.
    """
    if target_ratio == 1:
        return create_balanced_baseline(X, y, seed)

    rng = np.random.RandomState(seed)
    idx_minority = np.where(y == 1)[0]
    idx_majority = np.where(y == 0)[0]

    n_majority = len(idx_majority)
    n_minority_target = max(n_majority // target_ratio, 1)

    if n_minority_target < MIN_MINORITY_SIZE:
        # Try reducing majority instead
        n_minority_available = len(idx_minority)
        if n_minority_available < MIN_MINORITY_SIZE:
            return None
        n_majority_target = n_minority_available * target_ratio
        if n_majority_target > len(idx_majority):
            n_majority_target = len(idx_majority)
            actual_ratio = n_majority_target / n_minority_available
            if actual_ratio < target_ratio * 0.5:
                return None
        sampled_majority = rng.choice(idx_majority, size=n_majority_target, replace=False)
        sampled_minority = idx_minority
    else:
        if n_minority_target > len(idx_minority):
            n_minority_target = len(idx_minority)
        sampled_minority = rng.choice(idx_minority, size=n_minority_target, replace=False)
        sampled_majority = idx_majority

    idx = np.concatenate([sampled_minority, sampled_majority])
    rng.shuffle(idx)

    return X[idx], y[idx]


def prepare_splits(
    X: np.ndarray, y: np.ndarray, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train-test split with train-only median imputation."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
    )
    # Impute missing values: fit on train, apply to both
    if np.isnan(X_train).any():
        medians = np.nanmedian(X_train, axis=0)
        for j in range(X_train.shape[1]):
            mask_train = np.isnan(X_train[:, j])
            mask_test = np.isnan(X_test[:, j])
            if mask_train.any():
                X_train[mask_train, j] = medians[j]
            if mask_test.any():
                X_test[mask_test, j] = medians[j]
    return X_train, X_test, y_train, y_test
