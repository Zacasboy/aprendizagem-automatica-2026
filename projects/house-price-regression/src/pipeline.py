"""House price regression: predicting price from living area on a small dataset.

The dataset has 22 houses with two columns: area (m²) and price (€).
With so few points, the focus is on comparing model complexity honestly
with leave-one-out cross-validation instead of a single train/test split.

Run from the project folder:
    python src/pipeline.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "houses.csv"
RESULTS = ROOT / "results"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, header=None, names=["area_m2", "price_eur"])
    X, y = df[["area_m2"]], df["price_eur"]

    models = {
        f"Polynomial degree {d}": make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=d), LinearRegression()
        )
        for d in (1, 2, 3, 5)
    }

    metrics = {}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(X, y, color="black", zorder=3, label="Houses")
    grid = pd.DataFrame({"area_m2": np.linspace(X.min().iloc[0], X.max().iloc[0], 200)})
    for name, model in models.items():
        loo_pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
        model.fit(X, y)
        metrics[name] = {
            "loo_mae_eur": round(mean_absolute_error(y, loo_pred)),
            "loo_r2": round(r2_score(y, loo_pred), 3),
            "train_r2": round(model.score(X, y), 3),
        }
        ax.plot(grid, model.predict(grid), label=name)
        print(f"{name:22s} {metrics[name]}")

    lin = models["Polynomial degree 1"]
    slope = lin[-1].coef_[1] / lin[0].scale_[0]
    metrics["Polynomial degree 1"]["price_per_m2_eur"] = round(slope)

    ax.set_xlabel("Area (m²)")
    ax.set_ylabel("Price (€)")
    ax.set_title("Model fits: price vs area")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "model_fits.png", dpi=120)
    plt.close(fig)

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
