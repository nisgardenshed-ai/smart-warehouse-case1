---
title: Pharma Flu Logistics Optimizer
emoji: 💊
colorFrom: blue
colorTo: red
sdk: streamlit
sdk_version: 1.39.0
app_file: app.py
pinned: false
license: mit
short_description: Pharma DC optimizer with flu forecasting
---

# 💊 Pharma Flu Logistics Optimizer

A Streamlit dashboard for pharmaceutical distribution-center (DC) operations with
flu-aware demand forecasting and dual-layer clustering (warehouse picking +
cross-regional shipment waves).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Features
- 8 China regional outbreak scoring with WHO + CN CDC covariates
- Seasonal flu curve, 7/30/90-day SKU forecast with 95% bootstrap CI
- Dual-layer clustering: picking (KMeans / DBSCAN / HDBSCAN + Clarke-Wright) and
  shipment waves (GSP GB/T 28842 temperature segregation)
- 8 dashboard tabs, 7 KPI families, JSON presets, CSV export, EUR/CNY toggle
- Mandatory clickable ? tooltips on every input

See GitHub mirror: https://github.com/grimi2705/personal-programming
