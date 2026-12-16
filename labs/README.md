# Machine Learning Labs (2025/26)

Weekly lab work from the Machine Learning course of the Data Analysis degree at Instituto Politécnico da Guarda. Each folder holds the original notebook or script.

| Lab | Topic | Dataset | Techniques |
|---|---|---|---|
| [lab0-intro-regression](lab0-intro-regression) | First regression models | Wine Quality, house prices | Linear regression, train/test split, MSE and R² |
| [lab1-digits-linear-regression](lab1-digits-linear-regression) | Regression on image data | Handwritten digits (CSV) | Linear regression, error metrics |
| [lab2-digits-logistic-regression](lab2-digits-logistic-regression) | Multi-class classification | UCI Optical Digits (id 80) | Logistic regression |
| [lab3-digits-knn-pca](lab3-digits-knn-pca) | Dimensionality reduction | UCI Optical Digits | PCA, KNN, scaling, pipelines |
| [lab4-model-selection-cv](lab4-model-selection-cv) | Model selection | UCI Optical Digits | Cross-validation, logistic regression vs KNN, seaborn |
| [lab5-clustering-kmeans](lab5-clustering-kmeans) | Unsupervised learning | UCI Optical Digits | K-Means, PCA, clustering metrics |
| [lab6-heart-mlp](lab6-heart-mlp) | Neural networks | Heart Disease | Missing values, encoding, MLP classifier |

The polished, reproducible versions of the Lab 0 and Lab 6 problems are in [`../projects`](../projects).

## What I learned from Lab 6

The original Lab 6 notebook reported **100% accuracy**. That result was wrong: the code picked the last column (`encoded_sex`, a helper column) as the target and left the real target, `output`, among the input features, so the model could simply read the answer. Scaling was also fit on the whole dataset before the train/test split.

The [heart disease project](../projects/heart-disease-prediction) fixes both problems with a scikit-learn `Pipeline` and reaches a realistic **87% accuracy (ROC-AUC 0.905)**. A perfect score is usually a sign of data leakage, not of a perfect model.
