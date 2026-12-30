"""Data-grounded AI Business Assistant for natural-language BI & ML Q&A.

Answers business questions strictly from verified DuckDB warehouse tables and
persisted ML artifacts/reports so zero numbers are ever fabricated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import get_settings
from src.utils.exceptions import AssistantQueryError
from src.utils.io_helpers import load_dataframe, load_json
from src.utils.logger import get_logger
from src.warehouse.local_sql_runner import LocalWarehouseRunner

logger = get_logger(__name__)

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|PRAGMA)\b",
    flags=re.IGNORECASE,
)


@dataclass
class AssistantResponse:
    """Structured response returned by the BusinessAssistant."""

    question: str
    intent: str
    answer: str
    data: list[dict[str, Any]]
    sql_used: str | None = None


class BusinessAssistant:
    """Answers business questions about sales, customers, segments, churn, and forecasts."""

    def __init__(
        self,
        db_path: Path | None = None,
        processed_dir: Path | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.runner = LocalWarehouseRunner(db_path=db_path or settings.paths.duckdb_path)
        self.processed_dir = processed_dir or settings.paths.data_processed_dir
        self.reports_dir = reports_dir or settings.paths.models_reports_dir

    def _safe_load_ml_metrics(self) -> dict[str, Any]:
        metrics_path = self.reports_dir / "ml_metrics.json"
        if not metrics_path.exists():
            return {}
        return load_json(metrics_path)

    def _execute_read_only_sql(self, sql: str) -> pd.DataFrame:
        cleaned = sql.strip().rstrip(";")
        if FORBIDDEN_SQL_PATTERN.search(cleaned):
            raise AssistantQueryError(
                "Only read-only SELECT/WITH SQL queries are permitted",
                {"sql": cleaned[:120]},
            )
        if not re.match(r"^\s*(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
            raise AssistantQueryError(
                "Custom SQL must start with SELECT or WITH",
                {"sql": cleaned[:120]},
            )
        return self.runner.run_query(cleaned)

    def _detect_intent(self, question: str) -> str:
        q = question.lower().strip()
        if q.startswith("sql:"):
            return "custom_sql"
        if any(k in q for k in ("inventory", "stock", "low stock", "out of stock")):
            return "inventory_health"
        if any(k in q for k in ("new vs returning", "retention", "repeat")):
            return "new_vs_returning"
        if any(k in q for k in ("forecast", "predict", "next 30", "upcoming sales", "projection")):
            return "sales_forecast"
        if any(k in q for k in ("churn", "at risk", "retention", "leaving", "attrition")):
            return "churn_risk"
        if any(k in q for k in ("segment", "rfm", "cluster", "champion", "cohort")):
            return "customer_segments"
        if any(k in q for k in ("product", "category", "best selling", "top selling", "sku")):
            return "top_products"
        if any(k in q for k in ("region", "country", "geography", "city", "loyalty", "tier")):
            return "regional_performance"
        if any(k in q for k in ("payment", "refund", "failed", "credit card", "paypal")):
            return "payment_health"
        if any(k in q for k in ("month", "trend", "growth", "mom", "over time")):
            return "monthly_trend"
        return "executive_kpis"

    def ask(self, question: str) -> AssistantResponse:
        """Interpret a natural-language business question and return a grounded answer."""
        if not question or not question.strip():
            raise AssistantQueryError("Question cannot be empty")

        intent = self._detect_intent(question)
        logger.info("Assistant handling question intent=%s", intent)

        if intent == "custom_sql":
            raw_sql = question.split(":", 1)[1].strip()
            df = self._execute_read_only_sql(raw_sql)
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=f"Executed read-only SQL query and returned **{len(df)}** row(s).",
                data=df.head(50).to_dict(orient="records"),
                sql_used=raw_sql,
            )

        if intent == "inventory_health":
            df = self.runner.run_named_query("inventory_health")
            low_count = int((df["stock_qty"] <= 60).sum())
            out_count = int((df["stock_qty"] <= 0).sum())
            answer = (
                f"Inventory covers **{len(df)}** SKUs with **{int(df['stock_qty'].sum()):,}** total units: "
                f"**{low_count}** SKUs at or below 60 units and **{out_count}** out of stock."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=df.head(20).to_dict(orient="records"),
                sql_used="Named SQL query: inventory_health",
            )

        if intent == "new_vs_returning":
            df = self.runner.run_named_query("new_vs_returning_monthly")
            latest = df.iloc[-1]
            answer = (
                f"In **{latest['year_month']}**, **{int(latest['new_customers'])}** new customers and "
                f"**{int(latest['returning_customers'])}** returning customers generated orders."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=df.tail(12).to_dict(orient="records"),
                sql_used="Named SQL query: new_vs_returning_monthly",
            )

        if intent == "sales_forecast":
            fc_path = self.reports_dir / "forecast_30d.csv"
            if not fc_path.exists():
                raise AssistantQueryError("Sales forecast output has not been generated yet")
            fc_df = load_dataframe(fc_path)
            metrics = self._safe_load_ml_metrics().get("forecasting", {})
            best_model = metrics.get("best_model", "Forecast Model")
            best_rmse = metrics.get("models", {}).get(best_model, {}).get("rmse")
            total_fc = float(fc_df["predicted_revenue"].sum())
            avg_fc = float(fc_df["predicted_revenue"].mean())
            rmse_note = f" (test RMSE: ${best_rmse:,.2f})" if best_rmse is not None else ""
            answer = (
                f"Using **{best_model}**{rmse_note}, projected revenue for the next "
                f"**{len(fc_df)} days** is **${total_fc:,.2f}** "
                f"(average **${avg_fc:,.2f}/day**)."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=fc_df.to_dict(orient="records"),
            )

        if intent == "churn_risk":
            churn_path = self.processed_dir / "customer_churn_scores.parquet"
            if not churn_path.exists():
                raise AssistantQueryError("Customer churn scores have not been generated yet")
            churn_df = load_dataframe(churn_path)
            metrics = self._safe_load_ml_metrics().get("churn", {})
            best_model = metrics.get("best_model", "Churn Model")
            roc_auc = metrics.get("models", {}).get(best_model, {}).get("roc_auc")

            tier_counts = churn_df["churn_risk_tier"].value_counts().to_dict()
            high_risk = churn_df.loc[churn_df["churn_risk_tier"] == "High"].sort_values(
                "churn_probability", ascending=False
            )
            auc_note = f" (ROC-AUC: {roc_auc:.4f})" if roc_auc is not None else ""
            answer = (
                f"Scored **{len(churn_df)}** customers with **{best_model}**{auc_note}: "
                f"**{tier_counts.get('High', 0)}** High-risk, "
                f"**{tier_counts.get('Medium', 0)}** Medium-risk, and "
                f"**{tier_counts.get('Low', 0)}** Low-risk customers. "
                f"Showing top high-risk accounts below."
            )
            cols = [
                "customer_id",
                "region",
                "loyalty_tier",
                "recency_days",
                "frequency",
                "monetary",
                "churn_probability",
                "churn_risk_tier",
            ]
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=high_risk[cols].head(15).round(2).to_dict(orient="records"),
            )

        if intent == "customer_segments":
            seg_path = self.processed_dir / "customer_segments.parquet"
            if not seg_path.exists():
                raise AssistantQueryError("Customer segmentation output has not been generated yet")
            seg_df = load_dataframe(seg_path)
            summary = (
                seg_df.groupby("segment_name", as_index=False)
                .agg(
                    customers=("customer_id", "count"),
                    avg_recency_days=("recency_days", "mean"),
                    avg_frequency=("frequency", "mean"),
                    avg_monetary=("monetary", "mean"),
                    total_revenue=("monetary", "sum"),
                )
                .sort_values("total_revenue", ascending=False)
                .round(2)
            )
            top_seg = summary.iloc[0]
            answer = (
                f"Customers are grouped into **{len(summary)}** RFM segments. "
                f"The largest revenue-contributing segment is **{top_seg['segment_name']}** "
                f"with **{int(top_seg['customers'])}** customers and **${top_seg['total_revenue']:,.2f}** total revenue."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=summary.to_dict(orient="records"),
            )

        if intent == "top_products":
            sql = """
                SELECT p.category, p.product_name,
                       SUM(o.quantity) AS units_sold,
                       ROUND(SUM(o.realized_revenue), 2) AS total_revenue,
                       ROUND(SUM(o.gross_profit), 2) AS total_profit
                FROM FACT_ORDERS o
                INNER JOIN DIM_PRODUCT p ON o.product_id = p.product_id
                WHERE o.is_realized_sale = TRUE
                GROUP BY p.category, p.product_name
                ORDER BY total_revenue DESC
                LIMIT 10
            """
            df = self.runner.run_query(sql)
            top = df.iloc[0]
            answer = (
                f"The top revenue product is **{top['product_name']}** ({top['category']}) "
                f"generating **${top['total_revenue']:,.2f}** across **{int(top['units_sold'])}** units."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=df.to_dict(orient="records"),
                sql_used=sql.strip(),
            )

        if intent == "regional_performance":
            df = self.runner.run_named_query("regional_loyalty_performance")
            reg_totals = (
                df.groupby("region", as_index=False)["total_revenue"]
                .sum()
                .sort_values("total_revenue", ascending=False)
            )
            top_reg = reg_totals.iloc[0]
            answer = (
                f"Top region by realized revenue is **{top_reg['region']}** "
                f"with **${top_reg['total_revenue']:,.2f}**. Breakdown by region and loyalty tier is attached."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=df.to_dict(orient="records"),
                sql_used="Named SQL query: regional_loyalty_performance",
            )

        if intent == "payment_health":
            df = self.runner.run_named_query("payment_method_health")
            top_pm = df.iloc[0]
            answer = (
                f"**{top_pm['payment_method']}** leads payment volume with "
                f"**${top_pm['total_amount_paid']:,.2f}** across **{int(top_pm['total_transactions'])}** transactions "
                f"(failure rate: {top_pm['failure_rate_pct']}%, refund rate: {top_pm['refund_rate_pct']}%)."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=df.to_dict(orient="records"),
                sql_used="Named SQL query: payment_method_health",
            )

        if intent == "monthly_trend":
            df = self.runner.run_named_query("monthly_revenue_growth")
            latest = df.iloc[-1]
            peak = df.loc[df["monthly_revenue"].idxmax()]
            answer = (
                f"Latest month (**{latest['year_month']}**) recorded **${latest['monthly_revenue']:,.2f}** "
                f"(MoM growth: {latest['mom_growth_pct']}%). Peak month was **{peak['year_month']}** "
                f"at **${peak['monthly_revenue']:,.2f}**."
            )
            return AssistantResponse(
                question=question,
                intent=intent,
                answer=answer,
                data=df.tail(12).to_dict(orient="records"),
                sql_used="Named SQL query: monthly_revenue_growth",
            )

        # Default: executive_kpis
        df = self.runner.run_named_query("executive_kpis")
        kpi = df.iloc[0]
        answer = (
            f"Platform totals: **${kpi['total_realized_revenue']:,.2f}** realized revenue across "
            f"**{int(kpi['realized_orders'])}** realized orders ({int(kpi['active_customers'])} active customers), "
            f"gross profit **${kpi['total_gross_profit']:,.2f}** ({kpi['gross_margin_pct']}% margin), "
            f"and average order value **${kpi['avg_order_value']:,.2f}**."
        )
        return AssistantResponse(
            question=question,
            intent=intent,
            answer=answer,
            data=df.to_dict(orient="records"),
            sql_used="Named SQL query: executive_kpis",
        )
