# STATS19 Hotspot Baseline (Edinburgh)

A compact, reproducible Python baseline for spatial-temporal road collision hotspot modeling and decision-support visualisation, built as portfolio Project #1 for the **SAFER-AI** Research Assistant application at Edinburgh Napier University.

## Temporal Evaluation Results (Test Year: 2025)

| Model | Test Year | ROC-AUC | PR-AUC | Precision@50 |
|---|---:|---:|---:|---:|
| `lag_ksi_baseline` | 2025 | 0.5263 | 0.3711 | 0.40 |
| `logistic_regression` | 2025 | 0.4918 | 0.3583 | 0.36 |
| `hist_gradient_boosting` | 2025 | 0.5301 | 0.3888 | 0.36 |

## Project Structure

```text
stats19-hotspot-baseline/
├── README.md
├── requirements.txt
├── src/
│   ├── load_data.py
│   ├── features.py
│   ├── train_hotspot.py
│   └── make_charts.py
└── outputs/
    ├── metrics.csv
    ├── metrics.json
    └── hotspot_report.html

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python3 src/train_hotspot.py
PYTHONPATH=src python3 src/make_charts.py

cd ~/Projects/stats19-hotspot-baseline
