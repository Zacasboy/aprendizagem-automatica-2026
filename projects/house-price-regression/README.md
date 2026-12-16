# House Price Regression

Predicting house price from living area on a very small dataset (22 houses), and showing why a more complex model is not always a better one.

## Approach

- Polynomial regression of degree 1, 2, 3 and 5 (`PolynomialFeatures` + `LinearRegression` in a pipeline).
- With only 22 points, a single train/test split would be noisy, so every model is scored with **leave-one-out cross-validation**.

## Results

| Model | Train R² | Leave-one-out R² | Leave-one-out MAE |
|---|---|---|---|
| **Linear (degree 1)** | 0.929 | **0.912** | **€25,580** |
| Degree 2 | 0.930 | 0.901 | €26,385 |
| Degree 3 | 0.930 | 0.876 | €28,535 |
| Degree 5 | 0.946 | 0.860 | €31,062 |

The degree-5 curve fits the training data best but generalises worst: a textbook case of overfitting. The simple linear model wins, with an estimated **€1,581 per m²**.

![Model fits](results/model_fits.png)

## Run it

```bash
pip install -r ../../requirements.txt
python src/pipeline.py
```

## Skills shown

Linear and polynomial regression · bias–variance trade-off · leave-one-out cross-validation · scikit-learn pipelines

*Coursework origin: Machine Learning, Lab 0, Instituto Politécnico da Guarda.*
