"""Wine quality prediction: regression on physicochemical properties of white wine.

Run from the project folder:
    python src/pipeline.py

Outputs metrics and figures to results/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "winequality-white.csv"
RESULTS = ROOT / "results"
SEED = 42
TARGET = "quality"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, sep=";").drop_duplicates()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    df[TARGET].value_counts().sort_index().plot.bar(ax=axes[0], color="#8172B3")
    axes[0].set_title("Quality score distribution")
    df.corr()[TARGET].drop(TARGET).sort_values().plot.barh(ax=axes[1], color="#64B5CD")
    axes[1].set_title("Correlation with quality")
    fig.tight_layout()
    fig.savefig(RESULTS / "eda.png", dpi=120)
    plt.close(fig)

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "Baseline (mean)": DummyRegressor(),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=2000,
                         early_stopping=True, random_state=SEED),
        ),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
    }

    metrics, preds = {}, {}
    for name, model in models.items():
        cv_rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                                   scoring="neg_root_mean_squared_error").mean()
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        preds[name] = p
        metrics[name] = {
            "cv_rmse": round(float(cv_rmse), 3),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, p))), 3),
            "test_mae": round(mean_absolute_error(y_test, p), 3),
            "test_r2": round(r2_score(y_test, p), 3),
            "within_1_point": round(float(np.mean(np.abs(np.round(p) - y_test) <= 1)), 3),
        }
        print(f"{name:18s} {metrics[name]}")

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    best = min((n for n in metrics if n != "Baseline (mean)"), key=lambda n: metrics[n]["cv_rmse"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    jitter = np.random.default_rng(SEED).normal(0, 0.08, len(y_test))
    ax.scatter(y_test + jitter, preds[best], alpha=0.35, s=12)
    ax.plot([3, 9], [3, 9], "k--", lw=1)
    ax.set_xlabel("Actual quality")
    ax.set_ylabel("Predicted quality")
    ax.set_title(f"Predicted vs actual: {best}")
    fig.tight_layout()
    fig.savefig(RESULTS / "predicted_vs_actual.png", dpi=120)
    plt.close(fig)

    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#8172B3")
    ax.set_title("Feature importance (Random Forest)")
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=120)
    plt.close(fig)

    sns.reset_defaults()


if __name__ == "__main__":
    main()
