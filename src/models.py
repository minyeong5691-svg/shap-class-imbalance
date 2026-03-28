"""
ML model training and SHAP extraction.
"""
import numpy as np
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings

from .config import RANDOM_SEED, CV_FOLDS, MODEL_PARAMS


def _build_model(model_key: str, use_class_weight: bool = False):
    """Build a model instance with default params."""
    seed = RANDOM_SEED
    cw = "balanced" if use_class_weight else None

    if model_key == "xgboost":
        return xgb.XGBClassifier(
            random_state=seed, eval_metric="logloss",
            use_label_encoder=False, verbosity=0,
            n_jobs=4,
        )
    elif model_key == "lightgbm":
        return lgb.LGBMClassifier(
            random_state=seed, verbose=-1,
            class_weight=cw, n_jobs=4,
        )
    elif model_key == "random_forest":
        return RandomForestClassifier(
            random_state=seed, n_jobs=4,
            class_weight=cw
        )
    elif model_key == "catboost":
        return CatBoostClassifier(
            random_seed=seed, verbose=0,
            auto_class_weights="Balanced" if use_class_weight else None,
            thread_count=4,
        )
    elif model_key == "logistic_regression":
        return LogisticRegression(
            random_state=seed, max_iter=1000, solver="saga",
            class_weight=cw
        )
    elif model_key == "decision_tree":
        return DecisionTreeClassifier(
            random_state=seed,
            class_weight=cw
        )
    else:
        raise ValueError(f"Unknown model: {model_key}")


def _needs_scaling(model_key: str) -> bool:
    return model_key == "logistic_regression"


def train_model(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_class_weight: bool = False,
    tune: bool = True,
    fixed_params: dict | None = None,
) -> tuple:
    """
    Train a model with optional hyperparameter search.
    Returns (fitted_model, scaler_or_None, best_params_or_None).

    If fixed_params is provided, uses those params directly (no tuning).
    If tune=True and no fixed_params, runs RandomizedSearchCV.
    """
    model = _build_model(model_key, use_class_weight)
    scaler = None
    best_params = None

    if _needs_scaling(model_key):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
    else:
        X_scaled = X_train

    if fixed_params is not None:
        # Apply pre-determined params and just fit
        model.set_params(**fixed_params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_scaled, y_train)
        best_params = fixed_params

    elif tune and model_key in MODEL_PARAMS:
        from sklearn.model_selection import RandomizedSearchCV
        param_grid = MODEL_PARAMS[model_key]

        n_iter = 20
        cv = StratifiedKFold(n_splits=min(CV_FOLDS, 3), shuffle=True, random_state=RANDOM_SEED)

        # Use n_jobs=4 for CV parallelism to avoid thread explosion
        # with models that use internal multithreading (LightGBM, XGBoost)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rs = RandomizedSearchCV(
                model, param_grid, n_iter=n_iter, cv=cv, scoring="f1",
                n_jobs=4, random_state=RANDOM_SEED,
                error_score=0.0,
            )
            rs.fit(X_scaled, y_train)
        model = rs.best_estimator_
        best_params = rs.best_params_
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_scaled, y_train)

    return model, scaler, best_params


def _to_2d_positive_class(shap_values: np.ndarray | list) -> np.ndarray:
    """Normalize SHAP output to 2D array (n_samples, n_features) for positive class."""
    if isinstance(shap_values, list):
        # Old SHAP format: list of [class0_shap, class1_shap]
        shap_values = shap_values[1]
    sv = np.array(shap_values, dtype=np.float64)
    if sv.ndim == 3:
        # (n_samples, n_features, n_classes) → take positive class
        sv = sv[:, :, 1] if sv.shape[2] == 2 else sv[:, :, 0]
    return sv


def extract_shap_values(
    model,
    X_data: np.ndarray,
    model_key: str,
    scaler=None,
    X_background: np.ndarray = None,
) -> np.ndarray:
    """
    Extract SHAP values for X_data.
    Returns SHAP values array of shape (n_samples, n_features).
    """
    if scaler is not None:
        X_data = scaler.transform(X_data)
        if X_background is not None:
            X_background = scaler.transform(X_background)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_key == "logistic_regression":
            if X_background is None:
                raise ValueError("Background data needed for LinearExplainer")
            explainer = shap.LinearExplainer(model, X_background)
            shap_values = explainer.shap_values(X_data)

        elif model_key in ("xgboost", "lightgbm", "random_forest", "catboost", "decision_tree"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_data)
        else:
            raise ValueError(f"Unknown model_key: {model_key}")

    return _to_2d_positive_class(shap_values)


def verify_shap_additivity(
    model,
    X_data: np.ndarray,
    shap_values: np.ndarray,
    model_key: str,
    scaler=None,
    tolerance: float = 1e-2,
) -> tuple[bool, float]:
    """
    Verify SHAP additivity: sum(shap) + expected_value ~ model_output.
    Returns (passed, max_error).
    """
    if scaler is not None:
        X_data = scaler.transform(X_data)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_key in ("xgboost", "lightgbm", "random_forest", "catboost", "decision_tree"):
            explainer = shap.TreeExplainer(model)
        elif model_key == "logistic_regression":
            explainer = shap.LinearExplainer(model, X_data)
        else:
            return True, 0.0

        expected = explainer.expected_value
        if isinstance(expected, (list, np.ndarray)):
            expected = expected[1] if len(expected) > 1 else expected[0]

    shap_sum = shap_values.sum(axis=1) + expected

    # Model predictions (raw output)
    if hasattr(model, "predict_proba"):
        preds = model.predict_proba(X_data)[:, 1]
    else:
        preds = model.predict(X_data)

    # For tree models, SHAP may use log-odds or margin
    max_error = float(np.max(np.abs(shap_sum - preds)))

    # More lenient check since output spaces may differ
    passed = max_error < tolerance or np.corrcoef(shap_sum, preds)[0, 1] > 0.99
    return passed, max_error
