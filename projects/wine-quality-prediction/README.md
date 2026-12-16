# Wine Quality Prediction

Regression model that predicts the sensory quality score (0–10) of Portuguese white *Vinho Verde* from 11 lab measurements, benchmarked against a naive baseline.

## Problem

Wine tasting is slow and subjective. Can cheap physicochemical tests (alcohol, acidity, sulphates, density…) estimate the quality grade a panel of experts would give?

## Approach

- **Data:** 4,898 wines, reduced to 3,961 after removing exact duplicates (so the same wine cannot appear in both train and test).
- **Models:** mean baseline, Ridge regression, MLP neural network, Random Forest. Scaling lives inside each pipeline.
- **Validation:** 80/20 split plus 5-fold cross-validation on the training set.

## Results (test set)

| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Rounded prediction within ±1 |
|---|---|---|---|---|---|
| Baseline (mean) | 0.886 | 0.906 | 0.696 | 0.00 | 91.8% |
| Ridge Regression | 0.743 | 0.779 | 0.597 | 0.26 | 93.6% |
| MLP | 0.724 | 0.781 | 0.604 | 0.26 | 93.8% |
| **Random Forest** | **0.698** | **0.737** | **0.563** | **0.34** | **94.7%** |

Random Forest cuts the error by about 19% versus the baseline. Alcohol content is by far the strongest predictor, followed by volatile acidity and free sulfur dioxide. An R² of 0.34 is an honest result for this dataset: quality is a human judgement and most wines cluster at scores 5–7, so the extremes are hard to predict.

| EDA | Feature importance |
|---|---|
| ![EDA](results/eda.png) | ![Importance](results/feature_importance.png) |

## Run it

```bash
pip install -r ../../requirements.txt
python src/pipeline.py
```

## Skills shown

Python · pandas · scikit-learn · regression metrics (RMSE, MAE, R²) · baseline comparison · data cleaning (duplicates) · data visualisation

*Data: P. Cortez et al., UCI Wine Quality dataset. Coursework origin: Machine Learning, Lab 0/1, Instituto Politécnico da Guarda.*
