-- ============================================================================
-- Snowflake Star Schema DDL (Dimensions & Fact Tables)
-- ============================================================================

USE DATABASE ECOMMERCE_BI_DW;
USE SCHEMA ANALYTICS;

CREATE TABLE IF NOT EXISTS DIM_CUSTOMER (
    customer_key        INTEGER AUTOINCREMENT START 1 INCREMENT 1 PRIMARY KEY,
    customer_id         VARCHAR(32) NOT NULL UNIQUE,
    email               VARCHAR(128),
    age                 INTEGER,
    region              VARCHAR(64) NOT NULL,
    city                VARCHAR(64) NOT NULL,
    acquisition_channel VARCHAR(64) NOT NULL,
    loyalty_tier        VARCHAR(32) NOT NULL,
    signup_date         DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS DIM_PRODUCT (
    product_key     INTEGER AUTOINCREMENT START 1 INCREMENT 1 PRIMARY KEY,
    product_id      VARCHAR(32) NOT NULL UNIQUE,
    product_name    VARCHAR(128) NOT NULL,
    category        VARCHAR(64) NOT NULL,
    subcategory     VARCHAR(64) NOT NULL,
    supplier        VARCHAR(64) NOT NULL,
    unit_cost       NUMBER(12, 2) NOT NULL,
    unit_price      NUMBER(12, 2) NOT NULL,
    unit_margin     NUMBER(12, 2) NOT NULL,
    unit_margin_pct NUMBER(8, 4) NOT NULL,
    stock_qty       INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS DIM_DATE (
    date_key        INTEGER PRIMARY KEY,
    full_date       DATE NOT NULL UNIQUE,
    year            INTEGER NOT NULL,
    quarter         INTEGER NOT NULL,
    month           INTEGER NOT NULL,
    month_name      VARCHAR(16) NOT NULL,
    year_month      VARCHAR(7) NOT NULL,
    day_of_week     INTEGER NOT NULL,
    day_name        VARCHAR(16) NOT NULL,
    is_weekend      BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS DIM_PAYMENT_METHOD (
    payment_method_key INTEGER AUTOINCREMENT START 1 INCREMENT 1 PRIMARY KEY,
    payment_method     VARCHAR(64) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS FACT_ORDERS (
    order_id          VARCHAR(32) PRIMARY KEY,
    customer_id       VARCHAR(32) NOT NULL REFERENCES DIM_CUSTOMER(customer_id),
    product_id        VARCHAR(32) NOT NULL REFERENCES DIM_PRODUCT(product_id),
    date_key          INTEGER NOT NULL REFERENCES DIM_DATE(date_key),
    order_timestamp   TIMESTAMP_NTZ NOT NULL,
    order_date        DATE NOT NULL,
    quantity          INTEGER NOT NULL,
    unit_price        NUMBER(12, 2) NOT NULL,
    unit_cost         NUMBER(12, 2) NOT NULL,
    discount_pct      NUMBER(8, 4) NOT NULL,
    shipping_cost     NUMBER(12, 2) NOT NULL,
    gross_amount      NUMBER(12, 2) NOT NULL,
    discount_amount   NUMBER(12, 2) NOT NULL,
    net_sales         NUMBER(12, 2) NOT NULL,
    total_order_value NUMBER(12, 2) NOT NULL,
    cogs              NUMBER(12, 2) NOT NULL,
    realized_revenue  NUMBER(12, 2) NOT NULL,
    gross_profit      NUMBER(12, 2) NOT NULL,
    order_status      VARCHAR(32) NOT NULL,
    is_realized_sale  BOOLEAN NOT NULL,
    delivery_days     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS FACT_PAYMENTS (
    payment_id        VARCHAR(32) PRIMARY KEY,
    order_id          VARCHAR(32) NOT NULL REFERENCES FACT_ORDERS(order_id),
    payment_method    VARCHAR(64) NOT NULL,
    payment_status    VARCHAR(32) NOT NULL,
    payment_timestamp TIMESTAMP_NTZ NOT NULL,
    amount_paid       NUMBER(12, 2) NOT NULL,
    processing_fee    NUMBER(12, 2) NOT NULL,
    refunded_amount   NUMBER(12, 2) NOT NULL
);
