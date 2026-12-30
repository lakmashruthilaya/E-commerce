-- ============================================================================
-- Snowflake Stage Loading (COPY INTO) and Star-Schema Upsert (MERGE)
-- ============================================================================

USE DATABASE ECOMMERCE_BI_DW;
USE SCHEMA RAW;

CREATE FILE FORMAT IF NOT EXISTS PARQUET_FORMAT
    TYPE = PARQUET;

CREATE STAGE IF NOT EXISTS ECOMMERCE_INTERNAL_STAGE
    FILE_FORMAT = PARQUET_FORMAT;

-- Example PUT commands executed via SnowSQL / Python Snowflake Connector:
-- PUT file://data/processed/customers_clean.parquet @ECOMMERCE_INTERNAL_STAGE/customers/ OVERWRITE = TRUE;
-- PUT file://data/processed/products_clean.parquet  @ECOMMERCE_INTERNAL_STAGE/products/ OVERWRITE = TRUE;
-- PUT file://data/processed/orders_clean.parquet    @ECOMMERCE_INTERNAL_STAGE/orders/ OVERWRITE = TRUE;
-- PUT file://data/processed/payments_clean.parquet  @ECOMMERCE_INTERNAL_STAGE/payments/ OVERWRITE = TRUE;

MERGE INTO ANALYTICS.DIM_CUSTOMER AS tgt
USING (
    SELECT
        $1:customer_id::VARCHAR(32)         AS customer_id,
        $1:email::VARCHAR(128)              AS email,
        $1:age::INTEGER                     AS age,
        $1:region::VARCHAR(64)              AS region,
        $1:city::VARCHAR(64)                AS city,
        $1:acquisition_channel::VARCHAR(64) AS acquisition_channel,
        $1:loyalty_tier::VARCHAR(32)        AS loyalty_tier,
        $1:signup_date::DATE                AS signup_date
    FROM @ECOMMERCE_INTERNAL_STAGE/customers/
) AS src
ON tgt.customer_id = src.customer_id
WHEN MATCHED THEN UPDATE SET
    tgt.email = src.email,
    tgt.age = src.age,
    tgt.region = src.region,
    tgt.city = src.city,
    tgt.acquisition_channel = src.acquisition_channel,
    tgt.loyalty_tier = src.loyalty_tier
WHEN NOT MATCHED THEN INSERT (
    customer_id, email, age, region, city, acquisition_channel, loyalty_tier, signup_date
) VALUES (
    src.customer_id, src.email, src.age, src.region, src.city,
    src.acquisition_channel, src.loyalty_tier, src.signup_date
);

MERGE INTO ANALYTICS.DIM_PRODUCT AS tgt
USING (
    SELECT
        $1:product_id::VARCHAR(32)     AS product_id,
        $1:product_name::VARCHAR(128)  AS product_name,
        $1:category::VARCHAR(64)       AS category,
        $1:subcategory::VARCHAR(64)    AS subcategory,
        $1:supplier::VARCHAR(64)       AS supplier,
        $1:unit_cost::NUMBER(12, 2)    AS unit_cost,
        $1:unit_price::NUMBER(12, 2)   AS unit_price,
        $1:unit_margin::NUMBER(12, 2)  AS unit_margin,
        $1:unit_margin_pct::NUMBER(8, 4) AS unit_margin_pct,
        $1:stock_qty::INTEGER          AS stock_qty
    FROM @ECOMMERCE_INTERNAL_STAGE/products/
) AS src
ON tgt.product_id = src.product_id
WHEN MATCHED THEN UPDATE SET
    tgt.unit_cost = src.unit_cost,
    tgt.unit_price = src.unit_price,
    tgt.unit_margin = src.unit_margin,
    tgt.unit_margin_pct = src.unit_margin_pct,
    tgt.stock_qty = src.stock_qty
WHEN NOT MATCHED THEN INSERT (
    product_id, product_name, category, subcategory, supplier,
    unit_cost, unit_price, unit_margin, unit_margin_pct, stock_qty
) VALUES (
    src.product_id, src.product_name, src.category, src.subcategory, src.supplier,
    src.unit_cost, src.unit_price, src.unit_margin, src.unit_margin_pct, src.stock_qty
);
