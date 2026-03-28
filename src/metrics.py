"""
Five-dimensional SHAP stability evaluation metrics.
"""
import numpy as np
from scipy.stats import spearmanr


def rank_stability(shap_baseline: np.ndarray, shap_test: np.ndarray) -> float:
    """
    Spearman rank correlation between global feature importance vectors.
    Returns rho in [-1, 1]. Higher = more stable.
    """
    imp_base = np.mean(np.abs(shap_baseline), axis=0)
    imp_test = np.mean(np.abs(shap_test), axis=0)
    rho, _ = spearmanr(imp_base, imp_test)
    return float(rho) if not np.isnan(rho) else 0.0


def topk_overlap(shap_baseline: np.ndarray, shap_test: np.ndarray, k: int = 5) -> float:
    """
    Jaccard index for top-K feature sets.
    Returns value in [0, 1]. Higher = more overlap.
    """
    imp_base = np.mean(np.abs(shap_baseline), axis=0)
    imp_test = np.mean(np.abs(shap_test), axis=0)

    k = min(k, len(imp_base))
    topk_base = set(np.argsort(imp_base)[-k:])
    topk_test = set(np.argsort(imp_test)[-k:])

    intersection = len(topk_base & topk_test)
    union = len(topk_base | topk_test)

    return intersection / union if union > 0 else 0.0


def magnitude_consistency(shap_baseline: np.ndarray, shap_test: np.ndarray) -> float:
    """
    Cosine similarity between global feature importance vectors.
    Returns value in [-1, 1]. Higher = more consistent magnitude pattern.
    """
    imp_base = np.mean(np.abs(shap_baseline), axis=0)
    imp_test = np.mean(np.abs(shap_test), axis=0)

    dot = np.dot(imp_base, imp_test)
    norm_base = np.linalg.norm(imp_base)
    norm_test = np.linalg.norm(imp_test)

    if norm_base == 0 or norm_test == 0:
        return 0.0
    return float(dot / (norm_base * norm_test))


def direction_fidelity(shap_baseline: np.ndarray, shap_test: np.ndarray) -> float:
    """
    Sign agreement rate for mean SHAP values (not absolute).
    Returns value in [0, 1]. Higher = more signs preserved.
    """
    mean_base = np.mean(shap_baseline, axis=0)
    mean_test = np.mean(shap_test, axis=0)

    # Exclude near-zero values to avoid noise
    mask = np.abs(mean_base) > 1e-10
    if mask.sum() == 0:
        return 1.0

    agreement = np.sign(mean_base[mask]) == np.sign(mean_test[mask])
    return float(np.mean(agreement))


def value_divergence(shap_baseline: np.ndarray, shap_test: np.ndarray) -> float:
    """
    Normalized RMSD between global feature importance vectors.
    Returns value in [0, inf). Lower = less divergence.
    """
    imp_base = np.mean(np.abs(shap_baseline), axis=0)
    imp_test = np.mean(np.abs(shap_test), axis=0)

    rmsd = np.sqrt(np.mean((imp_base - imp_test) ** 2))
    value_range = np.max(imp_base) - np.min(imp_base)

    if value_range == 0:
        return 0.0
    return float(rmsd / value_range)


def compute_all_metrics(
    shap_baseline: np.ndarray, shap_test: np.ndarray, k: int = 5
) -> dict[str, float]:
    """Compute all five stability metrics."""
    return {
        "rank_stability": rank_stability(shap_baseline, shap_test),
        "topk_overlap": topk_overlap(shap_baseline, shap_test, k),
        "magnitude_consistency": magnitude_consistency(shap_baseline, shap_test),
        "direction_fidelity": direction_fidelity(shap_baseline, shap_test),
        "value_divergence": value_divergence(shap_baseline, shap_test),
    }
