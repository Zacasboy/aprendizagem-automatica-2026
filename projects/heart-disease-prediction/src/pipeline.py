"""Heart disease prediction: end-to-end classification pipeline.

Run from the project folder:
    python src/pipeline.py

Outputs metrics and figures to results/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "heart.csv"
RESULTS = ROOT / "results"
SEED = 42

TARGET = "output"
NUMERIC = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["sex"] = df["sex"].map({"M": 1, "F": 0})
    return df


def plot_eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df[TARGET].map({0: "No disease", 1: "Disease"}).value_counts().plot.bar(
        ax=axes[0], color=["#4C72B0", "#DD8452"]
    )
    axes[0].set_title("Class balance")
    axes[0].tick_params(axis="x", rotation=0)
    sns.heatmap(df[NUMERIC + [TARGET]].corr(), annot=True, fmt=".2f", cmap="vlag", ax=axes[1])
    axes[1].set_title("Correlation (numeric features)")
    fig.tight_layout()
    fig.savefig(RESULTS / "eda.png", dpi=120)
    plt.close(fig)


def build_models() -> dict:
    """Each model is a full Pipeline, so scaling is fit only on training folds (no leakage)."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7, 9, 11, 15]}),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED),
            {"clf__n_estimators": [200], "clf__max_depth": [3, 5, None]},
        ),
        "MLP": (
            MLPClassifier(max_iter=2000, random_state=SEED),
            {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)], "clf__alpha": [1e-3, 1e-2, 1e-1]},
        ),
    }, pre


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load_data()
    plot_eda(df)

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models, pre = build_models()
    metrics, fitted = {}, {}
    for name, (clf, grid) in models.items():
        search = GridSearchCV(Pipeline([("pre", pre), ("clf", clf)]), grid, cv=cv, scoring="roc_auc")
        search.fit(X_train, y_train)
        best = search.best_estimator_
        proba = best.predict_proba(X_test)[:, 1]
        pred = best.predict(X_test)
        metrics[name] = {
            "cv_roc_auc": round(float(search.best_score_), 3),
            "test_accuracy": round(accuracy_score(y_test, pred), 3),
            "test_f1": round(f1_score(y_test, pred), 3),
            "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
            "best_params": {k.replace("clf__", ""): str(v) for k, v in search.best_params_.items()},
        }
        fitted[name] = best
        print(f"{name:20s} {metrics[name]}")

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curves (test set)")
    fig.tight_layout()
    fig.savefig(RESULTS / "roc_curves.png", dpi=120)
    plt.close(fig)

    best_name = max(metrics, key=lambda n: metrics[n]["cv_roc_auc"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        fitted[best_name], X_test, y_test, display_labels=["No disease", "Disease"], ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix: {best_name}")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    rf = fitted["Random Forest"]
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).nlargest(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Top 10 features (Random Forest)")
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
