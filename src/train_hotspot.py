import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_grid_panel
from load_data import load_stats19_or_sample

FEATURES = [
    "lat_bin",
    "lon_bin",
    "month",
    "hour_band",
    "is_weekend",
    "speed_limit",
    "lag_ksi_mean",
]


def precision_at_k(y_true, y_score, k: int = 50) -> float:
    k = min(k, len(y_true))
    top_idx = pd.Series(y_score).nlargest(k).index
    return float(pd.Series(y_true).iloc[top_idx].mean())


def main() -> None:
    df = load_stats19_or_sample()
    panel = build_grid_panel(df)

    test_year = int(panel["year"].max())
    train = panel[panel["year"] < test_year]
    test = panel[panel["year"] == test_year]

    if train.empty or test.empty:
        raise ValueError("Need at least two distinct years in the dataset for a temporal split.")

    y_train = train["is_hotspot"].to_numpy()
    y_test = test["is_hotspot"].to_numpy()

    # Baseline 1: historical lag_ksi_mean ranking
    lag_scores = test["lag_ksi_mean"].to_numpy()

    # Baseline 2: Logistic Regression
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr.fit(train[FEATURES], y_train)
    lr_scores = lr.predict_proba(test[FEATURES])[:, 1]

    # Model 3: HistGradientBoosting
    hgb = HistGradientBoostingClassifier(max_depth=6, random_state=42)
    hgb.fit(train[FEATURES], y_train)
    hgb_scores = hgb.predict_proba(test[FEATURES])[:, 1]

    results = []
    for name, scores in [
        ("lag_ksi_baseline", lag_scores),
        ("logistic_regression", lr_scores),
        ("hist_gradient_boosting", hgb_scores),
    ]:
        results.append(
            {
                "model": name,
                "test_year": test_year,
                "roc_auc": round(float(roc_auc_score(y_test, scores)), 4),
                "pr_auc": round(float(average_precision_score(y_test, scores)), 4),
                "precision_at_50": round(precision_at_k(y_test, scores, 50), 4),
            }
        )

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
