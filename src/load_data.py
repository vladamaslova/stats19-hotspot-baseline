from pathlib import Path
import numpy as np
import pandas as pd


def load_stats19_or_sample(csv_path: str = "data/raw/stats19_collisions.csv") -> pd.DataFrame:
    """Load real STATS19 CSV if present; otherwise generate a small synthetic Edinburgh-area sample."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path, low_memory=False)
        rename_map = {}
        if "accident_severity" in df.columns and "collision_severity" not in df.columns:
            rename_map["accident_severity"] = "collision_severity"
        if "collision_year" in df.columns and "year" not in df.columns:
            rename_map["collision_year"] = "year"
        df = df.rename(columns=rename_map)
        return df

    rng = np.random.default_rng(42)
    n = 6000
    years = rng.choice([2021, 2022, 2023, 2024], size=n, p=[0.22, 0.24, 0.26, 0.28])
    months = rng.integers(1, 13, size=n)
    days = rng.integers(1, 29, size=n)
    hours = rng.integers(0, 24, size=n)

    centers = [(55.952, -3.188), (55.944, -3.215), (55.961, -3.165), (55.932, -3.175)]
    chosen = rng.integers(0, len(centers), size=n)
    lat = np.array([centers[i][0] for i in chosen]) + rng.normal(0, 0.025, size=n)
    lon = np.array([centers[i][1] for i in chosen]) + rng.normal(0, 0.035, size=n)

    dates = pd.to_datetime(
        {"year": years, "month": months, "day": days},
        errors="coerce",
    )
    times = [f"{h:02d}:{m:02d}" for h, m in zip(hours, rng.integers(0, 60, size=n))]

    return pd.DataFrame(
        {
            "date": dates.dt.strftime("%Y-%m-%d"),
            "time": times,
            "latitude": np.round(lat, 5),
            "longitude": np.round(lon, 5),
            "collision_severity": rng.choice([1, 2, 3], size=n, p=[0.03, 0.19, 0.78]),
            "speed_limit": rng.choice([20, 30, 40, 50, 60, 70], size=n, p=[0.18, 0.45, 0.12, 0.08, 0.09, 0.08]),
        }
    )
