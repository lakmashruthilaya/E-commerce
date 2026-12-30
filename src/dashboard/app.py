"""Interactive Streamlit BI & Predictive Analytics Dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import get_settings
from src.ai_assistant.assistant import BusinessAssistant
from src.ml.churn import predict_single_customer_churn
from src.utils.io_helpers import load_dataframe, load_json
from src.warehouse.local_sql_runner import LocalWarehouseRunner


@st.cache_data(ttl=120)
def load_dashboard_data() -> dict[str, Any]:
    """Load warehouse tables, ML scores, forecasts, and evaluation metrics."""
    settings = get_settings()
    runner = LocalWarehouseRunner()

    kpis = runner.run_named_query("executive_kpis").iloc[0].to_dict()
    monthly = runner.run_named_query("monthly_revenue_growth")
    daily_rolling = runner.run_named_query("daily_rolling_revenue")
    top_products = runner.run_named_query("top_products_by_category")
    regions = runner.run_named_query("regional_loyalty_performance")
    payments = runner.run_named_query("payment_method_health")
    inventory = runner.run_named_query("inventory_health")
    new_vs_ret = runner.run_named_query("new_vs_returning_monthly")

    orders = load_dataframe(settings.paths.data_processed_dir / "orders_clean.parquet")
    customers = load_dataframe(settings.paths.data_processed_dir / "customers_clean.parquet")
    products = load_dataframe(settings.paths.data_processed_dir / "products_clean.parquet")
    churn_scores = load_dataframe(
        settings.paths.data_processed_dir / "customer_churn_scores.parquet"
    )
    segments = load_dataframe(settings.paths.data_processed_dir / "customer_segments.parquet")
    forecast_df = load_dataframe(settings.paths.models_reports_dir / "forecast_30d.csv")
    ml_metrics = load_json(settings.paths.models_reports_dir / "ml_metrics.json")

    return {
        "kpis": kpis,
        "monthly": monthly,
        "daily_rolling": daily_rolling,
        "top_products": top_products,
        "regions": regions,
        "payments": payments,
        "inventory": inventory,
        "new_vs_ret": new_vs_ret,
        "orders": orders,
        "customers": customers,
        "products": products,
        "churn_scores": churn_scores,
        "segments": segments,
        "forecast_df": forecast_df,
        "ml_metrics": ml_metrics,
    }


def _render_executive_overview(data: dict[str, Any]) -> None:
    st.subheader("Executive Business Intelligence Overview")

    orders = data["orders"].merge(
        data["customers"][["customer_id", "region", "loyalty_tier"]], on="customer_id", how="left"
    ).merge(data["products"][["product_id", "category"]], on="product_id", how="left")

    col_f1, col_f2 = st.columns(2)
    selected_regions = col_f1.multiselect(
        "Filter by Region",
        sorted(orders["region"].unique().tolist()),
        default=sorted(orders["region"].unique().tolist()),
    )
    selected_categories = col_f2.multiselect(
        "Filter by Category",
        sorted(orders["category"].unique().tolist()),
        default=sorted(orders["category"].unique().tolist()),
    )

    filtered = orders.loc[
        orders["region"].isin(selected_regions) & orders["category"].isin(selected_categories)
    ]
    realized = filtered.loc[filtered["is_realized_sale"]]

    total_rev = float(realized["realized_revenue"].sum())
    total_profit = float(realized["gross_profit"].sum())
    margin_pct = (total_profit / total_rev * 100.0) if total_rev else 0.0
    aov = float(realized["realized_revenue"].mean()) if len(realized) else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Realized Revenue", f"${total_rev:,.2f}")
    c2.metric("Gross Profit", f"${total_profit:,.2f}", f"{margin_pct:.1f}% margin")
    c3.metric("Realized Orders", f"{len(realized):,}")
    c4.metric("Average Order Value", f"${aov:,.2f}")

    st.download_button(
        "Download Filtered Sales CSV",
        data=realized.to_csv(index=False).encode("utf-8"),
        file_name="filtered_sales_report.csv",
        mime="text/csv",
    )

    monthly_filtered = (
        realized.assign(year_month=realized["order_timestamp"].dt.to_period("M").astype(str))
        .groupby("year_month", as_index=False)[["realized_revenue", "gross_profit"]]
        .sum()
        .sort_values("year_month")
    )
    fig_trend = px.line(
        monthly_filtered,
        x="year_month",
        y=["realized_revenue", "gross_profit"],
        markers=True,
        title="Monthly Realized Revenue & Gross Profit",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    c_left, c_right = st.columns(2)
    cat_agg = (
        realized.groupby("category", as_index=False)["realized_revenue"]
        .sum()
        .sort_values("realized_revenue", ascending=False)
    )
    c_left.plotly_chart(
        px.bar(cat_agg, x="category", y="realized_revenue", title="Revenue by Category"),
        use_container_width=True,
    )

    reg_agg = (
        realized.groupby("region", as_index=False)["realized_revenue"]
        .sum()
        .sort_values("realized_revenue", ascending=False)
    )
    c_right.plotly_chart(
        px.pie(reg_agg, names="region", values="realized_revenue", title="Revenue Share by Region"),
        use_container_width=True,
    )


def _render_sql_analytics(data: dict[str, Any]) -> None:
    st.subheader("Warehouse Star-Schema SQL Analytics")
    st.caption("Queries powered by CTEs, multi-table JOINs, and SQL Window Functions.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Monthly MoM Growth", "Top Products (DENSE_RANK)", "Regional Loyalty Rank", "Payment Health"]
    )
    with tab1:
        st.dataframe(data["monthly"], use_container_width=True)
    with tab2:
        st.dataframe(data["top_products"], use_container_width=True)
    with tab3:
        st.dataframe(data["regions"], use_container_width=True)
    with tab4:
        st.dataframe(data["payments"], use_container_width=True)


def _render_forecasting_and_churn(data: dict[str, Any]) -> None:
    st.subheader("Predictive Analytics: Sales Forecasting & Customer Churn")
    ml = data["ml_metrics"]

    fc = ml["forecasting"]
    st.markdown(f"### 1. Daily Revenue Forecasting (Best Model: `{fc['best_model']}`)")
    st.dataframe(pd.DataFrame(fc["models"]).T.reset_index().rename(columns={"index": "Model"}), use_container_width=True)

    daily = data["daily_rolling"].tail(90).copy()
    fc_df = data["forecast_df"].copy()
    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=pd.to_datetime(daily["order_date"]),
            y=daily["daily_revenue"],
            mode="lines",
            name="Historical Daily Revenue (Last 90d)",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=pd.to_datetime(fc_df["forecast_date"]),
            y=fc_df["predicted_revenue"],
            mode="lines+markers",
            name=f"30-Day Forecast (${fc['forecast_total_revenue']:,.0f} total)",
        )
    )
    fig_fc.update_layout(title="Historical Revenue vs 30-Day Forward Forecast")
    st.plotly_chart(fig_fc, use_container_width=True)

    ch = ml["churn"]
    st.markdown(f"### 2. Customer Churn Prediction (Best Model: `{ch['best_model']}`)")
    st.dataframe(pd.DataFrame(ch["models"]).T.reset_index().rename(columns={"index": "Model"}), use_container_width=True)

    churn_scores = data["churn_scores"]
    tier_counts = churn_scores["churn_risk_tier"].value_counts().reset_index()
    tier_counts.columns = ["churn_risk_tier", "customers"]
    c1, c2 = st.columns([1, 2])
    c1.plotly_chart(
        px.bar(tier_counts, x="churn_risk_tier", y="customers", title="Customer Churn Risk Tiers"),
        use_container_width=True,
    )
    c2.dataframe(
        churn_scores.sort_values("churn_probability", ascending=False).head(15)[
            ["customer_id", "region", "loyalty_tier", "recency_days", "frequency", "monetary", "churn_probability", "churn_risk_tier"]
        ],
        use_container_width=True,
    )

    st.markdown("#### Live Customer Churn Simulator")
    with st.form("churn_simulator_form"):
        f1, f2, f3, f4 = st.columns(4)
        age = f1.number_input("Age", min_value=18, max_value=95, value=35)
        region = f2.selectbox("Region", ["North America", "Europe", "Asia-Pacific", "Latin America"])
        channel = f3.selectbox(
            "Channel", ["Organic Search", "Paid Social", "Email", "Referral", "Direct"]
        )
        tier = f4.selectbox("Loyalty Tier", ["Bronze", "Silver", "Gold", "Platinum"])

        g1, g2, g3, g4 = st.columns(4)
        recency = g1.number_input("Recency (days)", min_value=0, max_value=700, value=95)
        frequency = g2.number_input("Order Frequency", min_value=1, max_value=100, value=3)
        monetary = g3.number_input("Total Monetary ($)", min_value=10.0, max_value=50000.0, value=210.0)
        return_rate = g4.slider("Return/Cancel Rate", 0.0, 1.0, 0.15)

        submitted = st.form_submit_button("Predict Churn Risk")
        if submitted:
            payload = {
                "age": int(age),
                "region": region,
                "acquisition_channel": channel,
                "loyalty_tier": tier,
                "tenure_days": 365,
                "recency_days": int(recency),
                "frequency": int(frequency),
                "monetary": float(monetary),
                "avg_order_value": round(float(monetary) / max(int(frequency), 1), 2),
                "avg_discount_pct": 0.08,
                "avg_delivery_days": 5.5,
                "return_cancel_rate": float(return_rate),
                "category_diversity": min(int(frequency), 4),
                "total_items": int(frequency) * 2,
                "order_rate_per_month": round(int(frequency) / 12.0, 4),
            }
            res = predict_single_customer_churn(payload)
            st.success(
                f"Predicted Churn Probability: **{res['churn_probability']:.2%}** "
                f"(Risk Tier: **{res['churn_risk_tier']}**, Model: `{res['model_name']}`)"
            )


def _render_segmentation(data: dict[str, Any]) -> None:
    st.subheader("Customer Segmentation (RFM + K-Means)")
    seg_meta = data["ml_metrics"]["segmentation"]
    st.info(f"Optimal Clusters: **k = {seg_meta['best_k']}** | Silhouette Score: **{seg_meta['best_silhouette']}**")

    seg_df = data["segments"]
    profiles = pd.DataFrame(seg_meta["segment_profiles"])
    st.dataframe(profiles, use_container_width=True)

    fig = px.scatter(
        seg_df,
        x="recency_days",
        y="monetary",
        color="segment_name",
        size="frequency",
        hover_data=["customer_id", "region", "loyalty_tier"],
        title="Customer Segments: Recency vs Monetary Value",
    )
    st.plotly_chart(fig, use_container_width=True)

    settings = get_settings()
    diag_plots = [
        settings.paths.models_reports_dir / "ml" / "sales_forecast_evaluation.png",
        settings.paths.models_reports_dir / "ml" / "churn_evaluation.png",
        settings.paths.models_reports_dir / "ml" / "customer_segmentation.png",
    ]
    existing = [p for p in diag_plots if p.exists()]
    if existing:
        st.markdown("### Saved Model Evaluation Plots")
        for p in existing:
            st.image(str(p), caption=p.name, use_container_width=True)


def _render_inventory(data: dict[str, Any]) -> None:
    st.subheader("Inventory Analytics & Stock Alerts")
    inv = data["inventory"].copy()
    inv["stock_status"] = inv.apply(
        lambda r: "Out of Stock" if r["stock_qty"] <= 0 else ("Low Stock" if r["stock_qty"] <= 60 or r["days_of_supply"] <= 30 else "Healthy"),
        axis=1,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total SKUs", f"{len(inv):,}")
    c2.metric("Total Units on Hand", f"{int(inv['stock_qty'].sum()):,}")
    c3.metric("Low-Stock Alerts", f"{int((inv['stock_status'] == 'Low Stock').sum())}")
    c4.metric("Out-of-Stock SKUs", f"{int((inv['stock_status'] == 'Out of Stock').sum())}")
    st.plotly_chart(
        px.scatter(
            inv,
            x="stock_qty",
            y="units_sold_30d",
            color="stock_status",
            hover_data=["product_id", "product_name", "category", "days_of_supply"],
            title="On-Hand Stock vs 30-Day Sales Velocity",
        ),
        use_container_width=True,
    )
    st.dataframe(inv, use_container_width=True)


def _render_ai_assistant() -> None:
    st.subheader("AI Business Assistant")
    st.caption(
        "Ask natural-language questions grounded directly in the DuckDB warehouse and trained ML outputs. "
        "Prefix with `SQL:` to run custom read-only SELECT queries."
    )

    sample_questions = [
        "What is our total revenue and gross margin?",
        "Which top products generate the most revenue?",
        "What is the 30-day sales forecast?",
        "How many customers are at high churn risk?",
        "Show customer segments breakdown",
        "How are payment methods performing?",
    ]
    chosen_sample = st.selectbox("Quick Sample Questions", ["(Type your own below)"] + sample_questions)
    default_q = "" if chosen_sample == "(Type your own below)" else chosen_sample
    question = st.text_input("Ask a question about sales, customers, segments, churn, or forecasts:", value=default_q)

    if st.button("Ask Assistant", type="primary") and question.strip():
        assistant = BusinessAssistant()
        resp = assistant.ask(question.strip())
        st.markdown(f"**Intent:** `{resp.intent}`")
        st.markdown(resp.answer)
        if resp.sql_used:
            st.code(resp.sql_used, language="sql")
        if resp.data:
            st.dataframe(pd.DataFrame(resp.data), use_container_width=True)


def main() -> None:
    """Entry point for the Streamlit multi-page BI dashboard."""
    st.set_page_config(
        page_title="AI E-Commerce BI & Predictive Analytics",
        page_icon="📊",
        layout="wide",
    )
    st.title("AI-Powered E-Commerce BI & Predictive Analytics Platform")

    settings = get_settings()
    required_db = settings.paths.duckdb_path
    required_metrics = settings.paths.models_reports_dir / "ml_metrics.json"
    if not required_db.exists() or not required_metrics.exists():
        st.error(
            "Pipeline artifacts not found. Run `python -m src.run_pipeline` first to populate the warehouse and ML models."
        )
        return

    data = load_dashboard_data()
    page = st.sidebar.radio(
        "Navigation",
        [
            "Executive BI Overview",
            "SQL Analytics Explorer",
            "Forecasting & Churn Lab",
            "Customer Segmentation",
            "Inventory Analytics",
            "AI Business Assistant",
        ],
    )

    if page == "Executive BI Overview":
        _render_executive_overview(data)
    elif page == "SQL Analytics Explorer":
        _render_sql_analytics(data)
    elif page == "Forecasting & Churn Lab":
        _render_forecasting_and_churn(data)
    elif page == "Customer Segmentation":
        _render_segmentation(data)
    elif page == "Inventory Analytics":
        _render_inventory(data)
    else:
        _render_ai_assistant()


if __name__ == "__main__":
    main()
