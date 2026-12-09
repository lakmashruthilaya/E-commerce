# Power BI Integration Guide

## 1. Generate Fresh Star-Schema Exports
Run the master pipeline (which runs `src/etl/powerbi_exporter.py`) to populate `data/exports/`:
- `dim_customer.csv`
- `dim_product.csv`
- `dim_date.csv`
- `dim_payment_method.csv`
- `fact_orders.csv`
- `fact_payments.csv`
- `ml_customer_insights.csv`
- `ml_sales_forecast_30d.csv`

## 2. Import into Power BI Desktop
1. Open **Power BI Desktop** -> **Get Data** -> **Text/CSV** (or **Snowflake** using `ECOMMERCE_BI_DW.ANALYTICS`).
2. Load all exported tables from `data/exports/`.
3. Verify relationships in **Model View** according to [powerbi/dax_measures.md](../powerbi/dax_measures.md).
4. Mark `dim_date` as a **Date Table** using `dim_date[full_date]`.
5. Create a dedicated `_Measures` table and paste the DAX measures from [powerbi/dax_measures.md](../powerbi/dax_measures.md).

## 3. Recommended Report Pages
- **Executive Summary:** Cards for `[Total Realized Revenue]`, `[Gross Margin %]`, `[Average Order Value]`, `[MoM Revenue Growth %]`, plus monthly trend and regional map/bar charts.
- **Product & Category Profitability:** Matrix of `category` / `subcategory` with revenue, gross profit, and unit margin.
- **Customer Retention & Churn:** Scatter of `recency_days` vs `monetary` colored by `segment_name`, plus `[High Risk Churn Customers]` table sorted by `churn_probability`.
