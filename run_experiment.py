"""
Main Experiment Pipeline — XAI + Class Imbalance
=================================================
Runs the full experimental pipeline:
  1. Load datasets
  2. Create balanced baselines (tune hyperparams once)
  3. Apply imbalance ratios (reuse tuned params)
  4. Train models + extract SHAP
  5. Compute 5-dimensional stability metrics
  6. Compare mitigation strategies (RQ2)
  7. Save results incrementally

Design note: Hyperparameters are tuned ONCE on the balanced baseline
and reused for all imbalance ratios and mitigation strategies. This
isolates the effect of class imbalance from model architecture changes.

Usage:
  python run_experiment.py --mode pilot    # Quick test (3 datasets, 2 models)
  python run_experiment.py --mode full     # Full experiment (10 datasets, 6 models)
"""
import argparse
import time
import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

from src.config import (
    DATASETS, IMBALANCE_RATIOS, MITIGATION_STRATEGIES,
    PILOT_DATASETS, PILOT_RATIOS, PILOT_MODELS,
    RANDOM_SEED, TOP_K, N_SEEDS_BASELINE, MAX_SHAP_SAMPLES,
)
from src.data_loader import load_dataset, create_imbalanced_dataset, prepare_splits
from src.models import train_model, extract_shap_values
from src.metrics import compute_all_metrics
from src.mitigation import apply_mitigation


ALL_MODELS = [
    "xgboost", "lightgbm", "random_forest",
    "catboost", "logistic_regression", "decision_tree",
]


def _cap_shap_samples(X_test, y_test, seed=RANDOM_SEED):
    """Subsample test set for SHAP computation if too large."""
    if len(X_test) <= MAX_SHAP_SAMPLES:
        return X_test, y_test
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X_test), size=MAX_SHAP_SAMPLES, replace=False)
    return X_test[idx], y_test[idx]


def compute_performance(model, X_test, y_test, scaler=None) -> dict:
    """Compute accuracy, F1, and AUC for a fitted model."""
    X_proc = scaler.transform(X_test) if scaler else X_test
    try:
        y_pred = model.predict(X_proc)
        perf = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        }
        if hasattr(model, "predict_proba") and len(np.unique(y_test)) > 1:
            y_proba = model.predict_proba(X_proc)[:, 1]
            perf["auc"] = float(roc_auc_score(y_test, y_proba))
        else:
            perf["auc"] = np.nan
    except Exception:
        perf = {"accuracy": np.nan, "f1": np.nan, "auc": np.nan}
    return perf


def run_single_experiment(
    dataset_key: str,
    dataset_config: dict,
    model_key: str,
    ratios: list[int],
    strategies: list[str],
) -> list[dict]:
    """Run experiment for one dataset-model combination.

    Hyperparameters are tuned once on balanced data and reused.
    """
    results = []

    print(f"\n{'='*60}", flush=True)
    print(f"  Dataset: {dataset_config['name']} | Model: {model_key}", flush=True)
    print(f"{'='*60}", flush=True)

    # 1. Load dataset
    try:
        X, y, feature_names = load_dataset(dataset_key, dataset_config)
    except Exception as e:
        print(f"  [SKIP] Failed to load dataset: {e}", flush=True)
        return results

    n_total = len(y)
    n_minority = int(np.sum(y == 1))
    n_majority = int(np.sum(y == 0))
    native_ratio = n_majority / max(n_minority, 1)
    print(f"  N={n_total}, Min={n_minority}, Maj={n_majority}, Ratio=1:{native_ratio:.1f}", flush=True)

    # 2. Create balanced baseline: tune once, then average SHAP across seeds
    print(f"  [Step 1] Balanced baseline ({N_SEEDS_BASELINE} seeds, tune on seed 0)...", flush=True)
    baseline_shap_list = []
    best_params = None
    baseline_perf = {}

    for seed_i in range(N_SEEDS_BASELINE):
        seed = RANDOM_SEED + seed_i
        bal_data = create_imbalanced_dataset(X, y, target_ratio=1, seed=seed)
        if bal_data is None:
            continue
        X_bal, y_bal = bal_data
        X_train, X_test, y_train, y_test = prepare_splits(X_bal, y_bal, seed=RANDOM_SEED)

        if seed_i == 0:
            # Tune hyperparameters on first seed
            model, scaler, best_params = train_model(
                model_key, X_train, y_train, tune=True
            )
            baseline_perf = compute_performance(model, X_test, y_test, scaler)
            if best_params:
                print(f"  Best params: {best_params}", flush=True)
        else:
            # Reuse tuned params
            model, scaler, _ = train_model(
                model_key, X_train, y_train, tune=False, fixed_params=best_params
            )

        X_shap, _ = _cap_shap_samples(X_test, y_test)
        shap_vals = extract_shap_values(model, X_shap, model_key, scaler, X_train)
        baseline_shap_list.append(shap_vals)

    if not baseline_shap_list:
        print(f"  [SKIP] Could not create balanced baseline", flush=True)
        return results

    min_samples = min(s.shape[0] for s in baseline_shap_list)
    baseline_shap = np.mean([s[:min_samples] for s in baseline_shap_list], axis=0)
    print(f"  Baseline SHAP shape: {baseline_shap.shape}", flush=True)

    # Record baseline (ratio=1)
    results.append({
        "dataset": dataset_key,
        "dataset_name": dataset_config["name"],
        "model": model_key,
        "ratio": 1,
        "strategy": "none",
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_minority_train": int(np.sum(y_train == 1)),
        "rank_stability": 1.0,
        "topk_overlap": 1.0,
        "magnitude_consistency": 1.0,
        "direction_fidelity": 1.0,
        "value_divergence": 0.0,
        **baseline_perf,
    })

    # 3. RQ1: Test each imbalance ratio (reuse tuned params)
    print(f"  [Step 2] Imbalance ratios: {[r for r in ratios if r > 1]}", flush=True)

    for ratio in ratios:
        if ratio == 1:
            continue  # Already recorded above

        print(f"    Ratio 1:{ratio}...", end=" ", flush=True)
        imb_data = create_imbalanced_dataset(X, y, target_ratio=ratio, seed=RANDOM_SEED)
        if imb_data is None:
            print("SKIP (insufficient samples)", flush=True)
            continue

        X_imb, y_imb = imb_data
        X_train, X_test, y_train, y_test = prepare_splits(X_imb, y_imb, seed=RANDOM_SEED)

        model, scaler, _ = train_model(
            model_key, X_train, y_train, tune=False, fixed_params=best_params
        )
        X_shap, y_shap = _cap_shap_samples(X_test, y_test)
        shap_vals = extract_shap_values(model, X_shap, model_key, scaler, X_train)
        perf = compute_performance(model, X_test, y_test, scaler)

        n = min(baseline_shap.shape[0], shap_vals.shape[0])
        metrics = compute_all_metrics(baseline_shap[:n], shap_vals[:n], k=TOP_K)

        results.append({
            "dataset": dataset_key,
            "dataset_name": dataset_config["name"],
            "model": model_key,
            "ratio": ratio,
            "strategy": "none",
            "n_train": len(y_train),
            "n_test": len(y_test),
            "n_minority_train": int(np.sum(y_train == 1)),
            **metrics, **perf,
        })
        print(f"Rank={metrics['rank_stability']:.3f} TopK={metrics['topk_overlap']:.3f} "
              f"Cos={metrics['magnitude_consistency']:.3f} F1={perf.get('f1', 0):.3f}", flush=True)

    # 4. RQ2: Test mitigation strategies at worst achievable ratio
    worst_ratio = None
    for try_ratio in sorted(ratios, reverse=True):
        if try_ratio <= 1:
            continue
        if create_imbalanced_dataset(X, y, target_ratio=try_ratio, seed=RANDOM_SEED) is not None:
            worst_ratio = try_ratio
            break

    if worst_ratio is None:
        print("  [SKIP] No imbalanced ratio achievable for mitigation test", flush=True)
        return results

    print(f"  [Step 3] Mitigation strategies at ratio 1:{worst_ratio}", flush=True)
    imb_data = create_imbalanced_dataset(X, y, target_ratio=worst_ratio, seed=RANDOM_SEED)
    X_imb, y_imb = imb_data
    X_train, X_test, y_train, y_test = prepare_splits(X_imb, y_imb, seed=RANDOM_SEED)

    for strategy in strategies:
        if strategy == "none":
            continue

        print(f"    {strategy}...", end=" ", flush=True)
        X_res, y_res, use_cw = apply_mitigation(X_train, y_train, strategy)

        model, scaler, _ = train_model(
            model_key, X_res, y_res, use_class_weight=use_cw,
            tune=False, fixed_params=best_params
        )
        X_shap, y_shap = _cap_shap_samples(X_test, y_test)
        shap_vals = extract_shap_values(model, X_shap, model_key, scaler, X_res)
        perf = compute_performance(model, X_test, y_test, scaler)

        n = min(baseline_shap.shape[0], shap_vals.shape[0])
        metrics = compute_all_metrics(baseline_shap[:n], shap_vals[:n], k=TOP_K)

        results.append({
            "dataset": dataset_key,
            "dataset_name": dataset_config["name"],
            "model": model_key,
            "ratio": worst_ratio,
            "strategy": strategy,
            "n_train": len(y_res),
            "n_test": len(y_test),
            "n_minority_train": int(np.sum(y_res == 1)),
            **metrics, **perf,
        })
        print(f"Rank={metrics['rank_stability']:.3f} TopK={metrics['topk_overlap']:.3f}", flush=True)

    return results


def main():
    parser = argparse.ArgumentParser(description="XAI + Class Imbalance Experiment")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot",
                        help="pilot: 3 datasets × 2 models; full: all datasets × all models")
    args = parser.parse_args()

    project_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(project_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    if args.mode == "pilot":
        dataset_keys = PILOT_DATASETS
        model_keys = PILOT_MODELS
        ratios = PILOT_RATIOS
    else:
        dataset_keys = list(DATASETS.keys())
        model_keys = ALL_MODELS
        ratios = IMBALANCE_RATIOS

    strategies = MITIGATION_STRATEGIES
    csv_path = os.path.join(results_dir, f"results_{args.mode}.csv")

    print(f"\n{'#'*60}", flush=True)
    print(f"  XAI + Class Imbalance Experiment", flush=True)
    print(f"  Mode: {args.mode}", flush=True)
    print(f"  Datasets: {len(dataset_keys)} | Models: {len(model_keys)}", flush=True)
    print(f"  Ratios: {ratios}", flush=True)
    print(f"  Strategies: {strategies}", flush=True)
    print(f"{'#'*60}", flush=True)

    all_results = []
    start_time = time.time()

    # Resume support
    completed_combos = set()
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        if not existing_df.empty:
            for _, row in existing_df.iterrows():
                completed_combos.add((row["dataset"], row["model"]))
            all_results = existing_df.to_dict("records")
            print(f"\n  [RESUME] {len(all_results)} rows, {len(completed_combos)} combos", flush=True)

    total_combos = len(dataset_keys) * len(model_keys)
    combo_idx = 0

    for ds_key in dataset_keys:
        if ds_key not in DATASETS:
            print(f"\n[SKIP] {ds_key} not in DATASETS config", flush=True)
            continue
        ds_config = DATASETS[ds_key]

        for model_key in model_keys:
            combo_idx += 1

            if (ds_key, model_key) in completed_combos:
                print(f"\n[{combo_idx}/{total_combos}] {ds_key}+{model_key} DONE, skip", flush=True)
                continue

            print(f"\n[{combo_idx}/{total_combos}] {ds_key} + {model_key}", flush=True)
            t0 = time.time()

            try:
                results = run_single_experiment(
                    ds_key, ds_config, model_key, ratios, strategies
                )
                all_results.extend(results)

                # Incremental save
                pd.DataFrame(all_results).to_csv(csv_path, index=False)
                dt = time.time() - t0
                print(f"  [{combo_idx}/{total_combos}] Saved {len(results)} rows ({dt:.0f}s)", flush=True)

            except Exception as e:
                print(f"\n  [ERROR] {ds_key}+{model_key}: {e}", flush=True)
                import traceback
                traceback.print_exc()

    elapsed = time.time() - start_time
    df = pd.DataFrame(all_results)
    df.to_csv(csv_path, index=False)

    print(f"\n{'#'*60}", flush=True)
    print(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)
    print(f"  Total rows: {len(all_results)}", flush=True)
    print(f"  Saved: {csv_path}", flush=True)
    print(f"{'#'*60}", flush=True)

    if not df.empty:
        print("\n--- RQ1: Ratio vs Rank Stability ---", flush=True)
        rq1 = df[df["strategy"] == "none"].groupby("ratio")["rank_stability"].agg(["mean", "std", "count"])
        print(rq1.round(3), flush=True)

        rq2 = df[df["strategy"] != "none"]
        if not rq2.empty:
            print("\n--- RQ2: Mitigation Strategy ---", flush=True)
            rq2_summary = rq2.groupby("strategy")["rank_stability"].agg(["mean", "std", "count"])
            print(rq2_summary.round(3), flush=True)


if __name__ == "__main__":
    main()
