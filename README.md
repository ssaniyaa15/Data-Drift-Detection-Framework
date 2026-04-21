# Real-Time Data Drift Detection Framework for Clinical Prediction Models

This project monitors a clinical machine learning model (XGBoost for 30-day hospital readmission risk) in near real time and detects distributional and behavioral shift using three drift families: statistical drift, stream-based drift, and concept drift. It includes automated alerting, batch-level quality checks, JSONL drift logging, and a live Streamlit dashboard for monitoring model reliability and clinical risk-signals as production data evolves.

## Project Architecture

```text
drift_detection_framework/
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   └── README.md
│   └── processed/
│       └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── constants.py
│   ├── drift_report_exporter.py
│   ├── alerts/
│   │   ├── __init__.py
│   │   └── alert_engine.py
│   ├── dashboard/
│   │   ├── __init__.py
│   │   └── app.py
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── concept_drift.py
│   │   ├── statistical.py
│   │   └── stream_detectors.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── data_loader.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── predictor.py
│   │   └── train.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── pipeline.py
│   └── validation/
│       ├── __init__.py
│       └── schema_validator.py
├── tests/
│   ├── __init__.py
│   └── test_alert_engine.py
├── .gitignore
├── CHANGELOG.md
├── config.yaml
├── LICENSE
├── main.py
├── README.md
└── requirements.txt
```

## Dataset

Use the Diabetes 130-US Hospitals dataset from Kaggle: [https://www.kaggle.com/datasets/brandao/diabetes](https://www.kaggle.com/datasets/brandao/diabetes). Download `diabetic_data.csv` and place it in `/data/raw/`. The dataset is not included in this repository because Kaggle terms of use do not allow redistribution here.

## Setup & Installation

1. Clone the repository.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
3. Activate the virtual environment:
   - Windows (PowerShell):
     ```bash
     .\venv\Scripts\Activate.ps1
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Place `diabetic_data.csv` into `/data/raw/`.

## How to Run

```bash
python main.py --mode train
python main.py --mode monitor
python main.py --mode dashboard
```

## Drift Detectors Used

| Detector | Type | Library | What It Detects | Clinical Relevance |
|---|---|---|---|---|
| KS test | Statistical | SciPy | Numeric distribution shift between baseline and incoming batch | Flags shifts in lab/vital distributions that can affect risk scores |
| Chi-square | Statistical | SciPy | Categorical distribution shift | Detects demographic/care-pathway composition changes |
| PSI | Statistical | NumPy/Pandas | Magnitude of population shift per feature | Quantifies clinically meaningful distribution movement over time |
| ADWIN | Stream-based | River | Online drift in streaming error signal | Captures abrupt degradation in ongoing model behavior |
| DDM | Stream-based | River | Drift in classification error rate | Detects progressive degradation in predictive quality |
| Page-Hinkley | Stream-based | River | Mean shift in streaming probability/error signal | Highlights sudden operational changes impacting reliability |
| SHAP importance drift | Concept drift | SHAP | Change in top feature-importance ranking | Indicates changing clinical drivers of readmission risk |
| Evidently calibration drift | Concept drift | Evidently | Calibration shift between predicted risk and observed outcomes | Tracks probability trustworthiness for clinical decision support |

## Alert Severity Levels

| Level | Threshold Logic | Recommended Action |
|---|---|---|
| LOW | Weighted drift score < 1.0 with valid drift signal | Continue monitoring and verify data quality trends |
| MEDIUM | Weighted drift score 1.0 to 3.0, or HIGH suppressed by cooldown/multi-signal gating | Review model predictions for affected patient subgroups |
| HIGH | Weighted drift score > 3.0 with required multi-signal confirmation (statistical + stream/concept) and outside cooldown | Trigger model retraining and notify clinical informatics team |

## Key Features

- Real-time batch monitoring loop for production-like drift detection
- Statistical, stream, and concept drift detectors combined in one framework
- Weighted clinical alerting with cooldown suppression to reduce noise
- Data quality schema validation before drift processing
- Rolling PSI smoothing to reduce one-off anomaly false alarms
- Calibration diagnostics (Brier score, ECE, AUC tracking)
- Streamlit dashboard with KPI cards, trend charts, replay analysis, and CSV export
- JSONL drift log for auditability and downstream reporting

## Tech Stack

- Python 3.9+
- pandas, numpy, scikit-learn, xgboost, scipy
- alibi-detect, evidently, river
- streamlit, plotly, matplotlib
- shap, pydantic, rich, joblib, reportlab
- pytest

## License

This project is released under the MIT License. See the `LICENSE` file.

