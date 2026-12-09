# AI-Powered E-Commerce Business Intelligence & Predictive Analytics Platform

An end-to-end, industry-grade Business Intelligence (BI), Data Warehousing, Machine Learning, and AI Assistant platform for e-commerce analytics.

## Technology Stack

- **Data Engineering & Analytics:** Python 3.13, Pandas, NumPy, DuckDB (local SQL verification), Snowflake
- **Machine Learning:** Scikit-learn, XGBoost, Matplotlib / Seaborn / Plotly
- **Backend & AI Assistant:** FastAPI, Pydantic, Uvicorn, SQL-grounded Natural Language Analytics
- **Frontend & BI:** Streamlit, Power BI (Star Schema exports & DAX Semantic Layer)
- **Engineering Quality:** Structured logging, custom exception hierarchy, `pytest`, `pyproject.toml`

## Project Folder Structure

```text
.
├── .env.example                 # Environment variable template (Snowflake, API, LLM keys)
├── .gitignore                   # Git exclusion rules for data, secrets, logs, and artifacts
├── pyproject.toml               # Project metadata, pytest configuration, and tooling rules
├── README.md                    # High-level project overview and module roadmap
├── config/                      # Centralized configuration package
├── data/
│   ├── raw/                     # Raw synthetic e-commerce CSV/Parquet tables
│   ├── processed/               # Cleaned, validated, and feature-engineered datasets
│   └── exports/                 # Power BI-ready star schema & ML prediction exports
├── docs/
│   └── PROJECT_PLAN.md          # Detailed module-by-module implementation roadmap
├── logs/                        # Rotating pipeline, API, and model execution logs
├── models/
│   ├── artifacts/               # Serialized ML models, encoders, and scalers
│   └── reports/                 # Model evaluation metrics (JSON) and diagnostic plots
├── notebooks/                   # Optional exploratory analysis notebooks
├── powerbi/                     # Power BI DAX measures, schema docs, and template notes
├── sql/
│   ├── ddl/                     # Snowflake database, schema, warehouse, fact & dim DDL
│   ├── dml/                     # Snowflake COPY INTO / MERGE load scripts
│   └── analytics/               # Advanced SQL queries (joins, CTEs, window functions)
├── src/
│   ├── utils/                   # Logging, custom exceptions, and file I/O utilities
│   ├── data_generation/         # Synthetic e-commerce dataset generator
│   ├── etl/                     # Data cleaning, quality checks, EDA, & feature store
│   ├── warehouse/               # Snowflake connector & local SQL execution engine
│   ├── ml/                      # Sales forecasting, churn prediction, & segmentation
│   ├── ai_assistant/            # Data-grounded AI business Q&A assistant
│   ├── api/                     # FastAPI REST API for analytics, ML, and AI chat
│   └── dashboard/               # Interactive multi-page Streamlit dashboard
└── tests/                       # Unit and integration tests (pytest)
```

## Build Roadmap

See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for the full 9-module build plan, architecture, and verification gates.
