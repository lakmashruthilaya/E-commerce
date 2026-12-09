# System Architecture

## End-to-End Data & ML Flow

```text
[1. Data Generation] src/data_generation/generator.py
   └── Outputs: data/raw/{customers,products,orders,payments}.csv
          │
          ▼
[2. ETL Cleaning & EDA] src/etl/cleaner.py, src/etl/eda.py
   ├── Outputs: data/processed/*_clean.parquet
   └── Outputs: models/reports/cleaning_report.json, models/reports/eda/*
          │
          ▼
[3. Star-Schema Data Warehouse]
   ├── Snowflake DDL/DML: sql/ddl/*.sql, sql/dml/*.sql, src/warehouse/snowflake_client.py
   └── Local Verification DW: data/warehouse.duckdb via src/warehouse/local_sql_runner.py
          │   (DIM_CUSTOMER, DIM_PRODUCT, DIM_DATE, DIM_PAYMENT_METHOD, FACT_ORDERS, FACT_PAYMENTS)
          │
          ├───────────────────────────────────────────┐
          ▼                                           ▼
[4. ML Pipelines] src/ml/*                  [5. Power BI Exports] src/etl/powerbi_exporter.py
   ├── Forecasting: Ridge / RF / XGBoost       └── data/exports/*.csv + powerbi/dax_measures.md
   ├── Churn: LogReg / RF / XGBoost
   └── Segmentation: StandardScaler + K-Means
          │
          ▼
[6. Serving & Interactive Apps]
   ├── AI Business Assistant: src/ai_assistant/assistant.py
   ├── FastAPI REST Service:  src/api/main.py  (http://127.0.0.1:8000/docs)
   └── Streamlit Dashboard:   src/dashboard/app.py (http://127.0.0.1:8501)
```
