from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

from features import build_grid_panel
from load_data import load_stats19_or_sample


def main() -> None:
    df = load_stats19_or_sample()
    panel = build_grid_panel(df)

    top_cells = (
        panel.groupby(["lat_bin", "lon_bin"], as_index=False)
        .agg(total_ksi=("ksi_score", "sum"), total_collisions=("collisions", "sum"))
        .sort_values("total_ksi", ascending=False)
        .head(12)
    )
    top_cells["cell"] = [
        f"({lat:.2f}, {lon:.2f})" for lat, lon in zip(top_cells["lat_bin"], top_cells["lon_bin"])
    ]

    colours = ["#2a78d6" if i == 0 else "#94928a" for i in range(len(top_cells))]

    fig = go.Figure(
        go.Bar(
            x=top_cells["total_ksi"],
            y=top_cells["cell"],
            orientation="h",
            marker_color=colours,
            showlegend=False,
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, zeroline=False)
    fig.update_xaxes(
        title="Cumulative KSI-weighted proxy score (fatal=3, serious=2, slight=1)",
        showgrid=True,
        gridcolor="#e1e0d9",
        showline=True,
        linecolor="#c3c2b7",
        zeroline=False,
    )
    fig.update_layout(
        height=540,
        title=dict(
            text=(
                "<b>One Edinburgh grid cell leads cumulative KSI proxy score</b>"
                "<br><span style='font-size:13px;color:#52514e'>"
                "Top 12 spatial cells (0.01° grid), DfT STATS19 Edinburgh extract (provisional/proxy)"
                "</span>"
            ),
            x=0,
            xref="container",
            xanchor="left",
            y=1,
            yref="container",
            yanchor="top",
            pad=dict(t=16),
        ),
        margin=dict(l=160, t=110, b=70, r=30),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_dir / "hotspot_report.html")
    print("Saved outputs/hotspot_report.html")


if __name__ == "__main__":
    main()
