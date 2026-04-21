## v1.0.0

- Built end-to-end clinical drift monitoring pipeline with train, monitor, and dashboard modes.
- Added statistical drift detection (KS, chi-square, PSI) with rolling PSI smoothing.
- Added streaming drift detectors (ADWIN, DDM, Page-Hinkley) for online change detection.
- Added concept drift monitoring with SHAP ranking drift and calibration diagnostics (Brier, ECE, AUC).
- Added weighted clinical alert engine with cooldown suppression and root-cause narratives.
- Added batch schema/data-quality validation with warning flags persisted to drift logs.
- Added Streamlit dashboard pages for overview KPIs, feature drift, prediction drift, alerts, and batch replay.
- Added export/report utilities, artifact management, and release-ready repository scaffolding.
