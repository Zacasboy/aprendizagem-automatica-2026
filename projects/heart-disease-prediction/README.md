# Heart Disease Prediction

Binary classification of heart disease from 13 clinical measurements (303 patients), comparing four models with a leakage-free scikit-learn pipeline.

## Problem

Given age, sex, chest-pain type, blood pressure, cholesterol, max heart rate and other exam results, predict whether a patient has heart disease (`output = 1`). In a screening context a missed case is costly, so the comparison uses ROC-AUC and F1, not only accuracy.

## Approach

- **Preprocessing:** numeric features standardised, categorical codes (chest pain, thal, number of vessels…) one-hot encoded, all inside a `Pipeline` + `ColumnTransformer` so scaling is fit only on training folds.
- **Models:** Logistic Regression, K-Nearest Neighbours, Random Forest, MLP neural network.
- **Validation:** stratified 80/20 split, 5-fold stratified cross-validation with `GridSearchCV` (scoring = ROC-AUC) on the training set; the test set is used once at the end.

## Results (test set, 61 patients)

| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** (C = 0.1) | 0.896 | **0.869** | **0.886** | **0.905** |
| KNN (k = 7) | 0.896 | 0.787 | 0.822 | 0.882 |
| Random Forest (depth 3) | 0.891 | 0.820 | 0.853 | 0.894 |
| MLP (32 hidden units) | 0.878 | 0.770 | 0.806 | 0.871 |

A regularised logistic regression beats more complex models on this small dataset and remains fully interpretable. Chest-pain type, thalassemia result, ST depression (`oldpeak`), number of major vessels and max heart rate carry most of the signal.

| ROC curves | Feature importance |
|---|---|
| ![ROC](results/roc_curves.png) | ![Importance](results/feature_importance.png) |

## Run it

```bash
pip install -r ../../requirements.txt
python src/pipeline.py      # writes metrics.json and figures to results/
```

## Skills shown

Python · pandas · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV) · model evaluation (ROC-AUC, F1, confusion matrix) · matplotlib/seaborn

*Data: UCI Heart Disease (Cleveland subset). Coursework origin: Machine Learning, Lab 6, Instituto Politécnico da Guarda.*
