# Power BI Semantic Model & DAX Measures

Connect Power BI Desktop to the CSV files exported in `data/exports/` (or directly to Snowflake `ECOMMERCE_BI_DW.ANALYTICS`).

## Recommended Star-Schema Relationships
- `fact_orders[customer_id]` (*:1) -> `dim_customer[customer_id]`
- `fact_orders[product_id]` (*:1) -> `dim_product[product_id]`
- `fact_orders[date_key]` (*:1) -> `dim_date[date_key]`
- `fact_payments[order_id]` (*:1) -> `fact_orders[order_id]`
- `fact_payments[payment_method]` (*:1) -> `dim_payment_method[payment_method]`
- `ml_customer_insights[customer_id]` (1:1) -> `dim_customer[customer_id]`

## DAX Measures

```dax
Total Realized Revenue =
SUMX (
    FILTER ( fact_orders, fact_orders[is_realized_sale] = TRUE () ),
    fact_orders[realized_revenue]
)

Total Gross Profit =
SUM ( fact_orders[gross_profit] )

Gross Margin % =
DIVIDE ( [Total Gross Profit], [Total Realized Revenue], 0 )

Total Orders =
DISTINCTCOUNT ( fact_orders[order_id] )

Average Order Value =
DIVIDE (
    [Total Realized Revenue],
    CALCULATE ( DISTINCTCOUNT ( fact_orders[order_id] ), fact_orders[is_realized_sale] = TRUE () ),
    0
)

MoM Revenue Growth % =
VAR CurrentRev = [Total Realized Revenue]
VAR PrevRev = CALCULATE ( [Total Realized Revenue], DATEADD ( dim_date[full_date], -1, MONTH ) )
RETURN
DIVIDE ( CurrentRev - PrevRev, PrevRev, BLANK () )

High Risk Churn Customers =
CALCULATE (
    COUNTROWS ( ml_customer_insights ),
    ml_customer_insights[churn_risk_tier] = "High"
)

Forecasted 30D Revenue =
SUM ( ml_sales_forecast_30d[predicted_revenue] )
```
