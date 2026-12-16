# Machine Learning Portfolio

![Machine Learning Portfolio](assets/banner.png)

End-to-end machine learning projects in Python and scikit-learn, from data cleaning to model comparison and honest evaluation. Built during the Data Analysis degree at Instituto Politécnico da Guarda (Portugal), 2025/26.

## Projects

| Project | Task | Best model | Key result |
|---|---|---|---|
| [Heart Disease Prediction](projects/heart-disease-prediction) | Binary classification, 303 patients | Logistic Regression | ROC-AUC 0.905, accuracy 86.9% on held-out test |
| [Wine Quality Prediction](projects/wine-quality-prediction) | Regression, ~4,000 wines | Random Forest | RMSE 0.74 (19% better than baseline), 94.7% within ±1 point |
| [House Price Regression](projects/house-price-regression) | Regression, 22 houses | Linear Regression | Leave-one-out R² 0.91; shows overfitting of high-degree polynomials |

<p>
  <img src="projects/heart-disease-prediction/results/roc_curves.png" width="32%">
  <img src="projects/wine-quality-prediction/results/feature_importance.png" width="32%">
  <img src="projects/house-price-regression/results/model_fits.png" width="32%">
</p>

## Coursework labs

Seven weekly labs covering linear and logistic regression, KNN, PCA, cross-validation, K-Means clustering and neural networks: see [`labs/`](labs).

## Quality

Every push runs all three pipelines on GitHub Actions ([workflow](.github/workflows/pipelines.yml)), so the results in the READMEs stay reproducible.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter · GitHub Actions

## Run any project

```bash
git clone https://github.com/Zacasboy/machine-learning-portfolio.git
cd machine-learning-portfolio
pip install -r requirements.txt
cd projects/heart-disease-prediction && python src/pipeline.py
```

Each project writes its metrics (`results/metrics.json`) and figures to its `results/` folder.

## Author

**Zacarias Barros dos Santos**, Data Analysis student · [LinkedIn](https://linkedin.com/in/zacarias-barros-dos-santos-950980308)
