-- QUERY_NAME: executive_kpis
SELECT
    COUNT(DISTINCT o.order_id) AS total_orders,
    SUM(CASE WHEN o.is_realized_sale THEN 1 ELSE 0 END) AS realized_orders,
    (SELECT COUNT(DISTINCT customer_id) FROM DIM_CUSTOMER) AS total_customers,
    COUNT(DISTINCT o.customer_id) AS active_customers,
    (SELECT COUNT(DISTINCT product_id) FROM DIM_PRODUCT) AS total_products,
    ROUND(SUM(o.realized_revenue), 2) AS total_realized_revenue,
    ROUND(SUM(o.gross_profit), 2) AS total_gross_profit,
    ROUND(100.0 * SUM(o.gross_profit) / NULLIF(SUM(o.realized_revenue), 0), 2) AS gross_margin_pct,
    ROUND(AVG(CASE WHEN o.is_realized_sale THEN o.realized_revenue END), 2) AS avg_order_value,
    ROUND(SUM(p.refunded_amount), 2) AS total_refunded
FROM FACT_ORDERS o
LEFT JOIN FACT_PAYMENTS p ON o.order_id = p.order_id;

-- QUERY_NAME: monthly_revenue_growth
WITH monthly_sales AS (
    SELECT
        d.year_month,
        COUNT(o.order_id) AS order_count,
        ROUND(SUM(o.realized_revenue), 2) AS monthly_revenue,
        ROUND(SUM(o.gross_profit), 2) AS monthly_profit
    FROM FACT_ORDERS o
    INNER JOIN DIM_DATE d ON o.date_key = d.date_key
    WHERE o.is_realized_sale = TRUE
    GROUP BY d.year_month
)
SELECT
    year_month,
    order_count,
    monthly_revenue,
    monthly_profit,
    LAG(monthly_revenue) OVER (ORDER BY year_month) AS prev_month_revenue,
    ROUND(
        100.0 * (monthly_revenue - LAG(monthly_revenue) OVER (ORDER BY year_month))
        / NULLIF(LAG(monthly_revenue) OVER (ORDER BY year_month), 0),
        2
    ) AS mom_growth_pct,
    ROUND(SUM(monthly_revenue) OVER (ORDER BY year_month), 2) AS cumulative_revenue
FROM monthly_sales
ORDER BY year_month;

-- QUERY_NAME: weekly_revenue_trend
WITH weekly_sales AS (
    SELECT
        CAST(DATE_TRUNC('week', o.order_date) AS DATE) AS week_start,
        COUNT(o.order_id) AS weekly_orders,
        ROUND(SUM(o.realized_revenue), 2) AS weekly_revenue,
        ROUND(SUM(o.gross_profit), 2) AS weekly_profit
    FROM FACT_ORDERS o
    WHERE o.is_realized_sale = TRUE
    GROUP BY DATE_TRUNC('week', o.order_date)
)
SELECT
    week_start,
    weekly_orders,
    weekly_revenue,
    weekly_profit,
    ROUND(AVG(weekly_revenue) OVER (ORDER BY week_start ROWS BETWEEN 3 PRECEDING AND CURRENT ROW), 2) AS rolling_4w_avg_revenue
FROM weekly_sales
ORDER BY week_start;

-- QUERY_NAME: daily_rolling_revenue
WITH daily_sales AS (
    SELECT
        o.order_date,
        COUNT(o.order_id) AS daily_orders,
        ROUND(SUM(o.realized_revenue), 2) AS daily_revenue,
        ROUND(SUM(o.gross_profit), 2) AS daily_profit
    FROM FACT_ORDERS o
    WHERE o.is_realized_sale = TRUE
    GROUP BY o.order_date
)
SELECT
    order_date,
    daily_orders,
    daily_revenue,
    daily_profit,
    ROUND(AVG(daily_revenue) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS rolling_7d_avg_revenue,
    ROUND(SUM(daily_revenue) OVER (ORDER BY order_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW), 2) AS rolling_30d_sum_revenue
FROM daily_sales
ORDER BY order_date;

-- QUERY_NAME: category_performance
WITH cat_sales AS (
    SELECT
        p.category,
        COUNT(DISTINCT p.product_id) AS sku_count,
        COUNT(o.order_id) AS order_count,
        SUM(o.quantity) AS units_sold,
        ROUND(SUM(o.realized_revenue), 2) AS total_revenue,
        ROUND(SUM(o.gross_profit), 2) AS total_profit
    FROM FACT_ORDERS o
    INNER JOIN DIM_PRODUCT p ON o.product_id = p.product_id
    WHERE o.is_realized_sale = TRUE
    GROUP BY p.category
)
SELECT
    category,
    sku_count,
    order_count,
    units_sold,
    total_revenue,
    total_profit,
    ROUND(100.0 * total_profit / NULLIF(total_revenue, 0), 2) AS margin_pct,
    ROUND(100.0 * total_revenue / NULLIF(SUM(total_revenue) OVER (), 0), 2) AS revenue_share_pct
FROM cat_sales
ORDER BY total_revenue DESC;

-- QUERY_NAME: top_products_by_category
WITH product_perf AS (
    SELECT
        p.product_id,
        p.product_name,
        p.category,
        SUM(o.quantity) AS units_sold,
        ROUND(SUM(o.realized_revenue), 2) AS total_revenue,
        ROUND(SUM(o.gross_profit), 2) AS total_profit
    FROM FACT_ORDERS o
    INNER JOIN DIM_PRODUCT p ON o.product_id = p.product_id
    WHERE o.is_realized_sale = TRUE
    GROUP BY p.product_id, p.product_name, p.category
),
ranked_products AS (
    SELECT
        *,
        DENSE_RANK() OVER (PARTITION BY category ORDER BY total_revenue DESC) AS category_rank
    FROM product_perf
)
SELECT
    category,
    category_rank,
    product_id,
    product_name,
    units_sold,
    total_revenue,
    total_profit
FROM ranked_products
WHERE category_rank <= 3
ORDER BY category, category_rank;

-- QUERY_NAME: regional_loyalty_performance
WITH region_tier AS (
    SELECT
        c.region,
        c.loyalty_tier,
        COUNT(DISTINCT c.customer_id) AS ordering_customers,
        COUNT(o.order_id) AS total_orders,
        ROUND(SUM(o.realized_revenue), 2) AS total_revenue
    FROM FACT_ORDERS o
    INNER JOIN DIM_CUSTOMER c ON o.customer_id = c.customer_id
    WHERE o.is_realized_sale = TRUE
    GROUP BY c.region, c.loyalty_tier
)
SELECT
    region,
    loyalty_tier,
    ordering_customers,
    total_orders,
    total_revenue,
    ROUND(100.0 * total_revenue / NULLIF(SUM(total_revenue) OVER (), 0), 2) AS revenue_share_pct,
    RANK() OVER (PARTITION BY region ORDER BY total_revenue DESC) AS tier_rank_in_region
FROM region_tier
ORDER BY region, tier_rank_in_region;

-- QUERY_NAME: rfm_customer_ranking
WITH customer_max_date AS (
    SELECT MAX(order_date) AS max_order_date FROM FACT_ORDERS
),
customer_metrics AS (
    SELECT
        c.customer_id,
        c.region,
        c.loyalty_tier,
        CAST(m.max_order_date - MAX(o.order_date) AS INTEGER) AS recency_days,
        COUNT(o.order_id) AS frequency,
        ROUND(SUM(o.realized_revenue), 2) AS monetary
    FROM FACT_ORDERS o
    INNER JOIN DIM_CUSTOMER c ON o.customer_id = c.customer_id
    CROSS JOIN customer_max_date m
    WHERE o.is_realized_sale = TRUE
    GROUP BY c.customer_id, c.region, c.loyalty_tier, m.max_order_date
)
SELECT
    customer_id,
    region,
    loyalty_tier,
    recency_days,
    frequency,
    monetary,
    NTILE(4) OVER (ORDER BY recency_days DESC) AS r_quartile,
    NTILE(4) OVER (ORDER BY frequency ASC) AS f_quartile,
    NTILE(4) OVER (ORDER BY monetary ASC) AS m_quartile
FROM customer_metrics
ORDER BY monetary DESC;

-- QUERY_NAME: new_vs_returning_monthly
WITH first_orders AS (
    SELECT
        customer_id,
        MIN(order_date) AS first_order_date
    FROM FACT_ORDERS
    WHERE is_realized_sale = TRUE
    GROUP BY customer_id
),
classified_orders AS (
    SELECT
        d.year_month,
        o.customer_id,
        o.realized_revenue,
        CASE WHEN o.order_date = f.first_order_date THEN 'New' ELSE 'Returning' END AS customer_type
    FROM FACT_ORDERS o
    INNER JOIN DIM_DATE d ON o.date_key = d.date_key
    INNER JOIN first_orders f ON o.customer_id = f.customer_id
    WHERE o.is_realized_sale = TRUE
)
SELECT
    year_month,
    COUNT(DISTINCT CASE WHEN customer_type = 'New' THEN customer_id END) AS new_customers,
    COUNT(DISTINCT CASE WHEN customer_type = 'Returning' THEN customer_id END) AS returning_customers,
    ROUND(SUM(CASE WHEN customer_type = 'New' THEN realized_revenue ELSE 0 END), 2) AS new_revenue,
    ROUND(SUM(CASE WHEN customer_type = 'Returning' THEN realized_revenue ELSE 0 END), 2) AS returning_revenue
FROM classified_orders
GROUP BY year_month
ORDER BY year_month;

-- QUERY_NAME: inventory_health
WITH max_dt AS (
    SELECT MAX(order_date) AS max_order_date FROM FACT_ORDERS
),
prod_sales AS (
    SELECT
        o.product_id,
        SUM(CASE WHEN o.is_realized_sale THEN o.quantity ELSE 0 END) AS total_units_sold,
        SUM(
            CASE
                WHEN o.is_realized_sale AND o.order_date >= m.max_order_date - INTERVAL '30 days'
                THEN o.quantity
                ELSE 0
            END
        ) AS units_sold_30d,
        ROUND(SUM(CASE WHEN o.is_realized_sale THEN o.realized_revenue ELSE 0 END), 2) AS total_revenue,
        ROUND(SUM(CASE WHEN o.is_realized_sale THEN o.gross_profit ELSE 0 END), 2) AS total_profit
    FROM FACT_ORDERS o
    CROSS JOIN max_dt m
    GROUP BY o.product_id
)
SELECT
    p.product_id,
    p.product_name,
    p.category,
    p.subcategory,
    p.supplier,
    p.unit_cost,
    p.unit_price,
    p.stock_qty,
    ROUND(p.stock_qty * p.unit_cost, 2) AS inventory_cost_value,
    COALESCE(s.total_units_sold, 0) AS total_units_sold,
    COALESCE(s.units_sold_30d, 0) AS units_sold_30d,
    ROUND(COALESCE(s.units_sold_30d, 0) / 30.0, 2) AS avg_daily_units,
    CASE
        WHEN COALESCE(s.units_sold_30d, 0) = 0 THEN 999.0
        ELSE ROUND(p.stock_qty / (s.units_sold_30d / 30.0), 1)
    END AS days_of_supply,
    COALESCE(s.total_revenue, 0.0) AS total_revenue,
    COALESCE(s.total_profit, 0.0) AS total_profit
FROM DIM_PRODUCT p
LEFT JOIN prod_sales s ON p.product_id = s.product_id
ORDER BY p.stock_qty ASC, units_sold_30d DESC;

-- QUERY_NAME: payment_method_health
SELECT
    pm.payment_method,
    COUNT(fp.payment_id) AS total_transactions,
    ROUND(SUM(fp.amount_paid), 2) AS total_amount_paid,
    ROUND(SUM(fp.processing_fee), 2) AS total_processing_fees,
    ROUND(SUM(fp.refunded_amount), 2) AS total_refunded,
    ROUND(100.0 * SUM(CASE WHEN fp.payment_status = 'Failed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS failure_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN fp.payment_status = 'Refunded' THEN 1 ELSE 0 END) / COUNT(*), 2) AS refund_rate_pct
FROM FACT_PAYMENTS fp
INNER JOIN DIM_PAYMENT_METHOD pm ON fp.payment_method = pm.payment_method
GROUP BY pm.payment_method
ORDER BY total_amount_paid DESC;
