# Does Class Imbalance Undermine SHAP Explanations?

**A Multi-Domain Empirical Study of Feature Attribution Stability**

## Overview

This repository contains the complete source code, experimental results, and manuscript files for the paper:

> Kim, M. (2026). Does Class Imbalance Undermine SHAP Explanations? A Multi-Domain Empirical Study of Feature Attribution Stability. *Applied Intelligence* (under review).

## Repository Structure

```
.
├── run_experiment.py        # Main experiment script (10 datasets x 6 models x 7 ratios x 6 strategies)
├── generate_figures.py      # Figure generation for the manuscript
├── src/
│   ├── config.py            # Experiment configuration and hyperparameter search spaces
│   ├── data_loader.py       # Dataset loading and imbalance manipulation
│   ├── metrics.py           # Five-dimensional SHAP stability metrics
│   ├── mitigation.py        # Imbalance mitigation strategies (SMOTE, ADASYN, etc.)
│   └── models.py            # Model training and SHAP extraction
├── results/
│   ├── results_full.csv     # Full experiment results (619 observations)
│   └── results_pilot.csv    # Pilot run results
├── figures/                 # Generated figures (PDF + PNG)
└── latex/                   # LaTeX manuscript source files
```

## Requirements

- Python 3.10+
- scikit-learn >= 1.3
- xgboost >= 2.0
- lightgbm >= 4.0
- catboost >= 1.2
- shap >= 0.43
- imbalanced-learn >= 0.11
- scipy >= 1.11, numpy >= 1.24, pandas >= 2.0

## Reproduction

```bash
pip install -r requirements.txt  # (to be added)
python run_experiment.py          # Run full experiment (~2-4 hours)
python generate_figures.py        # Generate manuscript figures
```

All experiments use fixed random seed (42) for reproducibility.

## License

This project is provided for academic research purposes. Please cite the paper if you use this code.
