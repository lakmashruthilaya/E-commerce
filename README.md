# AI-Powered E-Commerce Business Intelligence & Predictive Analytics Platform

An industry-grade E-Commerce Business Intelligence (BI), Star-Schema Data Warehouse, Machine Learning, FastAPI, Streamlit, Power BI, and AI Assistant platform deployed on **Vercel** and runnable end-to-end locally.

## Architecture Overview

```text
[Synthetic E-Commerce Data] -> [ETL Cleaning & EDA] -> [Star Schema (Snowflake / DuckDB)]
                                                               │
         ┌─────────────────────────────────────────────────────┼────────────────────────────────┐
         ▼                                                     ▼                                ▼
[ML Pipelines (Forecasting, Churn, RFM)]       [Power BI CSV Exports + DAX]       [Vercel Snapshot & API]
  ├── Sales Forecasting + 95% CI                                                    ├── /api/* (FastAPI)
  ├── Customer Churn & Confidence                                                   └── / (PulseBI Web App)
  └── RFM K-Means Segmentation
```

- **Frontend (Vercel Production):** Responsive sidebar SPA ([public/index.html](public/index.html)) with Light/Dark themes, global Date & Category filters, Executive KPIs, Daily/Weekly/Monthly Sales Analytics, Customer CLV & Retention Cohorts, ML Backtesting & 95% CI Forecasting, Inventory Low-Stock & Velocity Monitor, AI Business Assistant, and CSV/JSON Report Exports.
- **Serverless API (Vercel):** Lightweight FastAPI backend ([api/index.py](api/index.py)) using `pyproject.toml` dependencies (`fastapi`, `pydantic`, `uvicorn`) and real precomputed warehouse + ML snapshot data ([api/snapshot.json](api/snapshot.json)).
- **Local Full Stack:** DuckDB star schema ([src/warehouse/local_sql_runner.py](src/warehouse/local_sql_runner.py)), Snowflake connector ([src/warehouse/snowflake_client.py](src/warehouse/snowflake_client.py)), Scikit-learn/XGBoost ML training ([src/ml/](src/ml/)), local FastAPI ([src/api/main.py](src/api/main.py)), and multi-page Streamlit dashboard ([src/dashboard/app.py](src/dashboard/app.py)).

## Installation & Local Setup

### 1. Create Virtual Environment & Install Full Local Stack
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```
*(Root `requirements.txt` and `pyproject.toml` `[project].dependencies` stay lean for Vercel Python serverless builds.)*

### 2. Run the End-to-End Data, Warehouse, ML & Snapshot Pipeline
```powershell
.\.venv\Scripts\python.exe -m src.run_pipeline
```
This generates synthetic data, runs ETL cleaning & EDA charts, builds the DuckDB star schema, trains & evaluates Forecasting/Churn/Segmentation models, exports Power BI CSVs to `data/exports/`, and updates `api/snapshot.json`.

### 3. Run Automated Tests & Linter
```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check config src api tests
```

### 4. Launch Localhost Servers
- **FastAPI Backend & Swagger Docs (`http://127.0.0.1:8000/docs`):**
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
  ```
- **Streamlit Dashboard (`http://127.0.0.1:8501`):**
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
  ```

## Vercel Deployment Instructions
1. Ensure `pyproject.toml` declares `fastapi`, `pydantic`, and `uvicorn` under `[project].dependencies` and `vercel.json` routes `/api/(.*)` -> `/api/index.py` and `/(.*)` -> `/public/$1`.
2. Push changes to the `master` branch on GitHub.
3. In Vercel Project Settings -> **Environments -> Production -> Branch Tracking**, set the production branch to `master` and deploy.
4. Verify live endpoints:
   - `GET /` (PulseBI Web Dashboard)
   - `GET /api/health`
   - `GET /api/snapshot`
   - `GET /api/docs` (Swagger UI)

## Additional Docs
- [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) — Module-by-module engineering roadmap
- [docs/architecture.md](docs/architecture.md) — System architecture diagram
- [docs/powerbi_guide.md](docs/powerbi_guide.md) — Power BI Desktop integration
- [powerbi/dax_measures.md](powerbi/dax_measures.md) — Reusable DAX KPIs
