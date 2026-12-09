# AI-Powered E-Commerce Business Intelligence & Predictive Analytics Platform

An end-to-end, industry-grade Business Intelligence (BI), Data Warehousing, Machine Learning, and AI Assistant platform for e-commerce analytics.

## Technology Stack

- **Data Engineering & Analytics:** Python 3.13, Pandas, NumPy, DuckDB (local SQL verification), Snowflake
- **Machine Learning:** Scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly
- **Backend & AI Assistant:** FastAPI, Pydantic, Uvicorn, SQL-grounded Natural Language Analytics
- **Frontend & BI:** Streamlit, Power BI (Star Schema exports & DAX Semantic Layer)
- **Engineering Quality:** Structured logging, custom exception hierarchy, `pytest`, `ruff`

## Quickstart

### 0. Install Local Full-Stack Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```
*(Root `requirements.txt` stays lightweight for Vercel Python serverless deployment.)*

### 1. Run the End-to-End Data, Warehouse & ML Pipeline
```powershell
.\.venv\Scripts\python.exe -m src.run_pipeline
```

### 2. Run Automated Tests & Linter
```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check config src tests
```

### 3. Launch Localhost Services
- **FastAPI Backend & Swagger Docs (`http://127.0.0.1:8000/docs`):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
- **Streamlit Interactive Dashboard (`http://127.0.0.1:8501`):**
```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

## Documentation
- [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) — Phased implementation roadmap
- [docs/architecture.md](docs/architecture.md) — End-to-end system architecture
- [docs/powerbi_guide.md](docs/powerbi_guide.md) — Power BI Desktop setup & relationships
- [powerbi/dax_measures.md](powerbi/dax_measures.md) — Reusable DAX KPIs
