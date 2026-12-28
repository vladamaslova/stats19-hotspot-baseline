import numpy as np
import pandas as pd


def build_grid_panel(df: pd.DataFrame, cell_deg: float = 0.01) -> pd.DataFrame:
    """Aggregate collisions into spatial-temporal cells with lagged KSI features."""
    needed = ["latitude", "longitude", "date", "time"]
    out = df.dropna(subset=[c for c in needed if c in df.columns]).copy()

    out["lat_bin"] = (np.floor(out["latitude"] / cell_deg) * cell_deg).round(4)
    out["lon_bin"] = (np.floor(out["longitude"] / cell_deg) * cell_deg).round(4)

    dt = pd.to_datetime(
        out["date"].astype(str) + " " + out["time"].astype(str),
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    out = out.assign(_dt=dt).dropna(subset=["_dt"])

    out["year"] = out["_dt"].dt.year
    out["month"] = out["_dt"].dt.month
    out["is_weekend"] = (out["_dt"].dt.dayofweek >= 5).astype(int)
    out["hour_band"] = (
        pd.cut(out["_dt"].dt.hour, bins=[-1, 5, 9, 15, 19, 23], labels=[0, 1, 2, 3, 4])
        .astype(int)
    )

    sev_col = "collision_severity" if "collision_severity" in out.columns else "accident_severity"
    sev = pd.to_numeric(out.get(sev_col), errors="coerce")
    out["ksi_weight"] = np.where(sev == 1, 3.0, np.where(sev == 2, 2.0, 1.0))

    speed = pd.to_numeric(out.get("speed_limit"), errors="coerce")
    out["speed_limit"] = speed

    panel = (
        out.groupby(
            ["lat_bin", "lon_bin", "year", "month", "hour_band", "is_weekend"],
            as_index=False,
        )
        .agg(
            collisions=("ksi_weight", "size"),
            ksi_score=("ksi_weight", "sum"),
            speed_limit=("speed_limit", "median"),
        )
    )

    panel = panel.sort_values(["lat_bin", "lon_bin", "year", "month", "hour_band"]).reset_index(drop=True)
    panel["lag_ksi_mean"] = (
        panel.groupby(["lat_bin", "lon_bin"])["ksi_score"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.0)
    )

    thresh = panel["ksi_score"].quantile(0.90)
    panel["is_hotspot"] = (panel["ksi_score"] >= thresh).astype(int)
    panel["speed_limit"] = panel["speed_limit"].fillna(panel["speed_limit"].median())
    return panel
