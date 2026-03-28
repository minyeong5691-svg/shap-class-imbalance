"""
Class imbalance mitigation strategies.
"""
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
import warnings

from .config import RANDOM_SEED


def apply_mitigation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Apply imbalance mitigation strategy to training data.
    Returns (X_resampled, y_resampled, use_class_weight).

    use_class_weight: if True, model should be trained with class_weight='balanced'
    instead of resampling.
    """
    if strategy == "none":
        return X_train, y_train, False

    if strategy == "class_weight":
        return X_train, y_train, True

    n_minority = np.sum(y_train == 1)
    n_majority = np.sum(y_train == 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if strategy == "smote":
            k = min(5, n_minority - 1)
            if k < 1:
                return X_train, y_train, False
            sampler = SMOTE(random_state=seed, k_neighbors=k)

        elif strategy == "adasyn":
            k = min(5, n_minority - 1)
            if k < 1:
                return X_train, y_train, False
            try:
                sampler = ADASYN(random_state=seed, n_neighbors=k)
            except Exception:
                return X_train, y_train, False

        elif strategy == "random_undersampling":
            sampler = RandomUnderSampler(random_state=seed)

        elif strategy == "smote_enn":
            k = min(5, n_minority - 1)
            if k < 1:
                return X_train, y_train, False
            sampler = SMOTEENN(
                smote=SMOTE(random_state=seed, k_neighbors=k),
                random_state=seed,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        try:
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        except Exception:
            return X_train, y_train, False

    return X_res, y_res, False
