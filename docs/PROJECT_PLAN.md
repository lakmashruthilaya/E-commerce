# Project Plan: AI-Powered E-Commerce Business Intelligence & Predictive Analytics Platform

## 1. Guiding Engineering Principles

1. **Incremental Delivery:** Built and verified one module at a time.
2. **Evidence-Based Metrics:** No fabricated model metrics or unverified claims; every metric is computed from actual train/test runs and verified via `pytest`.
3. **Cloud + Local Portability:** Snowflake DDL/DML and `snowflake-connector-python` integration are paired with a local SQL execution path (DuckDB) so all SQL analytics, ML pipelines, APIs, and dashboards run and test end-to-end even before Snowflake credentials are supplied.
4. **Production Hygiene:** Centralized configuration, rotating logs, typed schemas, custom exceptions, docstrings, and automated tests in every module.

---

## 2. Target System Architecture

```text
[Synthetic E-Commerce Generator]
        │  (customers, products, orders, payments)
        ▼
[Data Cleaning & EDA Pipeline] ──► [EDA Reports & Visualizations]
        │  (validated, deduplicated, enriched tables)
        ├──────────────────────────────────────┐
        ▼                                      ▼
[Snowflake Data Warehouse]             [ML Feature Store]
  (Star Schema: Facts & Dims)            ├── Sales Forecasting (XGBoost / Ridge / Baseline)
  ├── Advanced SQL Analytics             ├── Customer Churn (XGBoost / RandomForest / LogReg)
  └── Power BI Star-Schema Exports       └── Customer Segmentation (RFM + K-Means)
        │                                      │
        └──────────────────┬───────────────────┘
                           ▼
                 [FastAPI Service Layer]
                   ├── /analytics/*
                   ├── /predict/*
                   └── /assistant/ask (AI Business Assistant)
                           │
                           ▼
               [Streamlit Interactive BI Dashboard]
               [Power BI Desktop Semantic Model + DAX]
```

---

## 3. Module-by-Module Implementation Plan

### Module 1: Folder Structure & Project Plan *(Current)*
- **Scope:** Establish repository layout, package namespaces, `.gitignore`, `.env.example`, `pyproject.toml`, `README.md`, and `docs/PROJECT_PLAN.md`.
- **Verification:** Directory tree and package files exist cleanly on disk.

### Module 2: Core Configuration, Logging, Error Handling & Dependencies
- **Scope:**
  - Create `requirements.txt` and virtual environment `.venv`.
  - Build `config/settings.py` (environment-driven paths, Snowflake config, ML hyperparameters, API/LLM config).
  - Build `src/utils/exceptions.py` (domain-specific exception hierarchy: `DataValidationError`, `WarehouseConnectionError`, `ModelTrainingError`, `AssistantQueryError`).
  - Build `src/utils/logger.py` (console + rotating file logger).
  - Build `src/utils/io_helpers.py` (safe CSV/Parquet/JSON read/write helpers).
- **Tests:** `tests/test_config_and_utils.py`.

### Module 3: Realistic Synthetic E-Commerce Dataset Generator
- **Scope:**
  - Build `src/data_generation/generator.py` generating four interconnected tables with realistic seasonality, weekend spikes, regional trends, discounts, payment failures/refunds, and customer churn signals:
    - `customers.csv` (demographics, signup dates, acquisition channels, loyalty tier, region)
    - `products.csv` (categories, subcategories, unit cost, retail price, supplier, margin)
    - `orders.csv` (order timestamps, order status, quantities, unit prices, discounts, shipping cost)
    - `payments.csv` (payment method, transaction status, installment/processing fees, refunded amounts)
  - Intentionally inject realistic data quality anomalies (controlled nulls, duplicate records, formatting inconsistencies, negative/outlier edge cases) for Module 4's cleaning pipeline to catch and resolve.
- **Tests:** `tests/test_data_generation.py` (referential integrity, schema checks, row counts, anomaly injection verification).

### Module 4: Data Cleaning, Validation & Exploratory Data Analysis (EDA)
- **Scope:**
  - Build `src/etl/cleaner.py` (deduplication, missing value imputation, datatype enforcement, outlier handling, referential integrity validation, derived revenue/margin/net-sales columns).
  - Build `src/etl/eda.py` (summary statistics, cohort & category aggregations, correlation analysis, automated EDA report JSON + publication-grade Matplotlib/Seaborn charts saved to `models/reports/eda/`).
- **Tests:** `tests/test_etl_pipeline.py` (assert zero duplicate IDs, valid date ranges, positive net quantities, non-null critical keys, generated EDA artifacts).

### Module 5: Snowflake Data Warehouse & Advanced SQL Analytics
- **Scope:**
  - `sql/ddl/01_create_warehouse_and_schema.sql`: Virtual warehouse, database (`ECOMMERCE_BI_DW`), schemas (`RAW`, `ANALYTICS`).
  - `sql/ddl/02_create_star_schema.sql`:
    - Dimensions: `DIM_CUSTOMER`, `DIM_PRODUCT`, `DIM_DATE`, `DIM_PAYMENT_METHOD`.
    - Facts: `FACT_ORDERS`, `FACT_PAYMENTS`.
  - `sql/dml/01_load_star_schema.sql`: Stage creation, `COPY INTO`, and `MERGE` upserts.
  - `sql/analytics/01_advanced_kpi_queries.sql`: Multi-table joins, CTEs, and window functions (`RANK`, `DENSE_RANK`, `LAG`, `LEAD`, rolling 7-day/30-day revenue `SUM() OVER`, customer cohort retention, RFM SQL view, YoY/MoM growth).
  - `src/warehouse/snowflake_client.py`: Real `snowflake-connector-python` wrapper with parameterized execution and graceful error handling.
  - `src/warehouse/local_sql_runner.py`: DuckDB-backed star-schema builder & SQL query executor so every analytics query is tested locally with real results.
- **Tests:** `tests/test_warehouse_sql.py` (execute DDL/analytics SQL against local star schema and verify non-empty, accurate KPI outputs; mock Snowflake connector tests).

### Module 6: Machine Learning Models, Evaluation & Visualizations
- **Scope:**
  - `src/ml/features.py`: Feature engineering for time-series forecasting, customer churn, and RFM segmentation.
  - `src/ml/forecasting.py`: Daily/weekly revenue forecasting comparing baseline, Ridge/RandomForest, and XGBoost Regressor with time-based train/test split (MAE, RMSE, MAPE, R² + actual-vs-predicted plots).
  - `src/ml/churn.py`: Customer churn prediction comparing Logistic Regression, Random Forest, and XGBoost Classifier with stratified split, class imbalance handling, ROC-AUC, PR-AUC, F1, precision/recall, confusion matrix, ROC curve, and feature importance plots.
  - `src/ml/segmentation.py`: RFM computation + StandardScaler + K-Means clustering with Elbow & Silhouette analysis, cluster profiling, and 2D/3D segment visualizations.
  - `src/ml/evaluate.py`: Unified metric persistence (`models/reports/ml_metrics.json`) and artifact registry.
- **Tests:** `tests/test_ml_models.py` (end-to-end training/evaluation assertions, valid metric bounds, saved `.joblib` artifacts, inference sanity checks).

### Module 7: AI Business Assistant & FastAPI Backend
- **Scope:**
  - `src/ai_assistant/assistant.py`: Data-grounded AI Business Assistant capable of answering natural-language business questions about revenue, top products, regional trends, churn risk, customer segments, and forecasts. Supports optional OpenAI/Gemini API integration *plus* a deterministic intent-parser + SQL/Pandas execution engine so it works offline with zero fake numbers and cites exact computed figures.
  - `src/api/schemas.py`, `src/api/routes/*.py`, `src/api/main.py`: FastAPI application exposing health checks, KPI summaries, forecasting endpoints, churn scoring endpoints, customer segment lookup, and `/assistant/ask`.
- **Tests:** `tests/test_api_and_assistant.py` (FastAPI `TestClient` tests for every endpoint and assistant query grounding).

### Module 8: Interactive Streamlit Dashboard & Power BI Integration
- **Scope:**
  - `src/dashboard/app.py` and multi-page modules (`Executive Overview`, `Sales & Cohort Analytics`, `Forecasting & Churn Lab`, `Customer Segmentation`, `AI Business Assistant`): Interactive filters, Plotly charts, model diagnostics viewer, live inference forms, and conversational AI assistant UI.
  - `src/etl/powerbi_exporter.py` & `powerbi/dax_measures.md` & `docs/powerbi_guide.md`: Export clean star-schema CSV/Parquet files to `data/exports/`, document relationships, and provide ready-to-paste DAX measures (Total Revenue, MoM Growth %, Gross Margin %, Churn Risk Rate, Customer LTV).
- **Tests:** `tests/test_dashboard_and_exports.py` (verify dashboard data loaders, Power BI export schema integrity, and Streamlit smoke check).

### Module 9: End-to-End Integration, Final QA & Documentation
- **Scope:**
  - Master pipeline runner (`src/run_pipeline.py`) to execute generation -> cleaning -> EDA -> warehouse -> ML -> Power BI exports.
  - Full `pytest` suite execution, coverage verification, and final `README.md` + `docs/architecture.md` updates with real observed metrics.
