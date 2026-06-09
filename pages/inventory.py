"""
pages/inventory.py
Inventory page — Case 1: Smart Warehouse Sorting & Dispatch System

Focus: bin-level monitoring, replenishment recommendations,
promotion suggestions, inventory turnover, SKU category breakdown.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_generator import (
    TEMP_COLD,
    TEMP_FROZEN,
    TEMP_ROOM,
    NEAR_EXPIRY_THRESHOLD_DAYS,
)
from forecast import demand_split_by_client
from metrics import InventoryKPIs, inventory_kpis, to_dict
from visualization import (
    bin_inventory_heatmap,
    client_breakdown_chart,
    near_expiry_table,
    sku_category_chart,
    temp_zone_inventory_chart,
    turnover_distribution_chart,
)


# ---------------------------------------------------------------------------
# UI helpers (mirroring app.py styling)
# ---------------------------------------------------------------------------
def _kpi_card(label: str, value: str, delta: float, delta_label: str = "vs Normal") -> None:
    color_class = "kpi-delta-down" if delta < 0 else "kpi-delta-up" if delta > 0 else ""
    arrow = "↓" if delta < 0 else "↑" if delta > 0 else "→"
    st.html(
        f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta {color_class}">{arrow} {abs(delta):.1f}% {delta_label}</div>
    </div>
    """
    )


def _info_card(title: str, key_signals: list[str], how_to_use: list[str]) -> None:
    key_html = ""
    for s in key_signals:
        parts = s.split("—", 1)
        if len(parts) == 2:
            key_html += f'<div style="font-size:13px;color:#374151;margin-bottom:6px;line-height:1.4;"><b>{parts[0].strip()}</b> — {parts[1].strip()}</div>'
        else:
            key_html += f'<div style="font-size:13px;color:#374151;margin-bottom:6px;line-height:1.4;">{s.strip()}</div>'

    use_html = ""
    for s in how_to_use:
        parts = s.split("—", 1)
        if len(parts) == 2:
            use_html += f'<div style="font-size:13px;color:#374151;margin-bottom:6px;line-height:1.4;"><b>{parts[0].strip()}</b> — {parts[1].strip()}</div>'
        else:
            use_html += f'<div style="font-size:13px;color:#374151;margin-bottom:6px;line-height:1.4;">{s.strip()}</div>'

    st.html(
        f"""
    <div class="info-card">
        <div style="display:flex;align-items:flex-start;gap:12px;margin-bottom:16px;">
            <div style="font-size:20px;color:#6b7280;">ⓘ</div>
            <div>
                <div style="font-size:15px;font-weight:600;color:#111827;margin-bottom:4px;">{title}</div>
                <div style="font-size:13px;color:#6b7280;line-height:1.5;">
                    This is the inventory control-tower view. It tells a warehouse manager whether stock health, bin utilization, expiry pressure, and replenishment needs are under control.
                </div>
            </div>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:24px;">
            <div>
                <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;">Key Signals</div>
                {key_html}
            </div>
            <div>
                <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;">How to use it</div>
                {use_html}
            </div>
        </div>
    </div>
    """
    )


def _temp_pill(temp: str) -> str:
    if TEMP_ROOM in temp:
        return '<span class="pill pill-ambient">Ambient</span>'
    if TEMP_COLD in temp:
        return '<span class="pill pill-cold">Cold-chain</span>'
    return '<span class="pill pill-frozen">Frozen</span>'


def _risk_pill(risk: str) -> str:
    return f'<span class="pill pill-{risk.lower()}">{risk}</span>'


# ---------------------------------------------------------------------------
# Data helpers: replenishment & promotion recommendations
# ---------------------------------------------------------------------------
def _build_replenishment_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Identify bins needing replenishment based on low stock or expiry dominance."""
    if orders.empty:
        return pd.DataFrame()

    bin_stats = orders.groupby(["location_id", "zone", "temp"]).agg(
        total_qty=("qty", "sum"),
        n_skus=("sku_id", "nunique"),
        near_expiry_skus=("near_expiry", "sum"),
        avg_shelf_days=("shelf_remaining_days", "mean"),
    ).reset_index()

    bin_stats["qty_per_sku"] = bin_stats["total_qty"] / bin_stats["n_skus"].clip(lower=1)
    # Flag low-stock bins
    bin_stats["low_stock"] = bin_stats["qty_per_sku"] < 20
    # Flag expiry-risk bins
    bin_stats["expiry_risk"] = (bin_stats["near_expiry_skus"] / bin_stats["n_skus"].clip(lower=1)) > 0.3

    alerts = bin_stats[(bin_stats["low_stock"]) | (bin_stats["expiry_risk"])].copy()
    if alerts.empty:
        return pd.DataFrame()

    def _action(row):
        if row["low_stock"] and row["expiry_risk"]:
            return "Urgent: Replenish + Rotate FEFO"
        if row["low_stock"]:
            return "Replenish stock"
        return "Rotate FEFO / Discount"

    def _priority(row):
        if row["low_stock"] and row["expiry_risk"]:
            return "High"
        if row["expiry_risk"]:
            return "Med"
        return "Low"

    alerts["action"] = alerts.apply(_action, axis=1)
    alerts["priority"] = alerts.apply(_priority, axis=1)
    alerts = alerts.sort_values("priority", key=lambda s: s.map({"High": 0, "Med": 1, "Low": 2}))
    return alerts[["location_id", "zone", "temp", "total_qty", "n_skus", "qty_per_sku", "avg_shelf_days", "action", "priority"]].head(30)


def _build_promotion_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Suggest promotions for near-expiry items with low velocity."""
    if orders.empty:
        return pd.DataFrame()

    # Items with ≤60 days remaining
    promo = orders[orders["shelf_remaining_days"] <= 60].copy()
    if promo.empty:
        return pd.DataFrame()

    # Velocity = how many times this SKU appears (proxy for outbound frequency)
    sku_velocity = orders.groupby("sku_id").size().reset_index(name="order_count")
    promo = promo.merge(sku_velocity, on="sku_id", how="left")

    # Low velocity = fewer than median order count
    median_vel = sku_velocity["order_count"].median()
    promo["low_velocity"] = promo["order_count"] < median_vel

    def _suggest(row):
        days = row["shelf_remaining_days"]
        if days <= 30:
            discount = "50%"
        elif days <= 45:
            discount = "30%"
        else:
            discount = "15%"
        if row["low_velocity"]:
            return f"Flash sale {discount} + bundle"
        return f"Standard promo {discount}"

    promo["promotion"] = promo.apply(_suggest, axis=1)
    promo = promo.sort_values("shelf_remaining_days")
    return promo[["sku_id", "sku_name", "tier", "temp", "shelf_remaining_days", "case_value", "order_count", "promotion"]].head(30)


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
def inventory_page(data: dict, baseline: dict, currency: str, scenario_mult: float) -> None:
    """Render the Inventory page.

    Args:
        data: current scenario data dict (orders, warehouse, catalog, ...)
        baseline: Normal scenario baseline dict
        currency: "CNY" or "EUR"
        scenario_mult: current flu intensity multiplier
    """
    st.title("Inventory")
    st.caption("Stock health, bin-level monitoring, smart replenishment, and promotion recommendations.")
    st.divider()

    _info_card(
        "How this page works",
        key_signals=[
            "Near-expiry share — Stock with ≤90 days remaining. Accelerates under flu pressure.",
            "Bin-level utilization — Which warehouse locations are overloaded or understocked.",
            "Replenishment alerts — Intelligent recommendations for restock and FEFO rotation.",
            "Promotion candidates — Near-expiry items that should be discounted to avoid scrap.",
            "Inventory turnover — Estimated days to clear stock; high values signal overstock.",
        ],
        how_to_use=[
            "Start with replenishment alerts — Resolve high-priority bins first to prevent stockouts.",
            "Review promotion candidates weekly — Items <30 days need flash-sale urgency.",
            "Check temperature-zone balance — Ensure cold-chain capacity is not overloaded.",
            "Watch turnover trends — Values >120 days signal a procurement or reallocation review.",
        ],
    )

    # KPIs
    ik = inventory_kpis(data["orders"], scenario_mult)
    ik_base = inventory_kpis(baseline["orders"], 1.0)

    # Row 1 — existing core KPIs
    inv_cols = st.columns(4)
    with inv_cols[0]:
        delta = ik.near_expiry_items - ik_base.near_expiry_items
        delta_pct = (delta / max(ik_base.near_expiry_items, 1)) * 100
        _kpi_card("Near-expiry items", f"{ik.near_expiry_items}", delta_pct)
    with inv_cols[1]:
        cold_share = float((data["orders"]["temp"] != TEMP_ROOM).mean() * 100)
        cold_share_base = float((baseline["orders"]["temp"] != TEMP_ROOM).mean() * 100)
        _kpi_card("Cold-chain share", f"{cold_share:.1f}%", cold_share - cold_share_base)
    with inv_cols[2]:
        _kpi_card("General scrap", f"{ik.general_scrap_pct:.2f}%", 0.0)
    with inv_cols[3]:
        _kpi_card("Flu scrap", f"{ik.flu_scrap_pct:.2f}%", ik.acceleration_flu_pct)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2 — NEW bin-level & turnover KPIs
    inv_cols2 = st.columns(4)
    with inv_cols2[0]:
        turnover_delta = ((ik.avg_turnover_days - ik_base.avg_turnover_days) / max(ik_base.avg_turnover_days, 1)) * 100
        _kpi_card("Avg turnover days", f"{ik.avg_turnover_days:.0f}", turnover_delta)
    with inv_cols2[1]:
        stock_delta = ((ik.low_stock_bins - ik_base.low_stock_bins) / max(ik_base.low_stock_bins, 1)) * 100
        _kpi_card("Low-stock bins", f"{ik.low_stock_bins}", stock_delta)
    with inv_cols2[2]:
        repl_delta = ((ik.replenishment_alerts - ik_base.replenishment_alerts) / max(ik_base.replenishment_alerts, 1)) * 100
        _kpi_card("Replenish alerts", f"{ik.replenishment_alerts}", repl_delta)
    with inv_cols2[3]:
        promo_delta = ((ik.promotion_candidates - ik_base.promotion_candidates) / max(ik_base.promotion_candidates, 1)) * 100
        _kpi_card("Promo candidates", f"{ik.promotion_candidates}", promo_delta)

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Section 1: Bin-Level Monitoring + Temperature Breakdown
    # -----------------------------------------------------------------------
    st.markdown("#### Bin-Level Inventory Monitoring")
    bin_cols = st.columns(2)
    with bin_cols[0]:
        st.plotly_chart(
            bin_inventory_heatmap(data["orders"], data["warehouse"]),
            use_container_width=True,
            key="inv_bin_heatmap",
        )
    with bin_cols[1]:
        st.plotly_chart(
            temp_zone_inventory_chart(data["orders"]),
            use_container_width=True,
            key="inv_temp_zone",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Section 2: SKU Category + Turnover Distribution
    # -----------------------------------------------------------------------
    st.markdown("#### Inventory Structure & Turnover")
    struct_cols = st.columns(2)
    with struct_cols[0]:
        st.plotly_chart(
            sku_category_chart(data["orders"]),
            use_container_width=True,
            key="inv_sku_cat",
        )
    with struct_cols[1]:
        st.plotly_chart(
            turnover_distribution_chart(data["orders"]),
            use_container_width=True,
            key="inv_turnover",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Section 3: Smart Recommendations
    # -----------------------------------------------------------------------
    st.markdown("#### Smart Recommendations")
    reco_cols = st.columns(2)
    with reco_cols[0]:
        st.markdown("**Replenishment & Reallocation Alerts**")
        repl_df = _build_replenishment_table(data["orders"])
        if repl_df.empty:
            st.info("No replenishment alerts — all bins look healthy.")
        else:
            def _style_priority(val):
                color = {"High": "#fee2e2", "Med": "#ffedd5", "Low": "#d1fae5"}.get(val, "")
                return f"background-color: {color}; color: black"

            styled = repl_df.style.apply(
                lambda r: [_style_priority(r["priority"]) if c == "priority" else "" for c in repl_df.columns],
                axis=1,
            )
            st.dataframe(styled, use_container_width=True, key="inv_repl_table")

    with reco_cols[1]:
        st.markdown("**Promotion Suggestions for Near-Expiry Stock**")
        promo_df = _build_promotion_table(data["orders"])
        if promo_df.empty:
            st.info("No promotion candidates — near-expiry stock is minimal.")
        else:
            def _style_days(val):
                if val <= 30:
                    return "background-color: #fee2e2; color: black"
                if val <= 45:
                    return "background-color: #ffedd5; color: black"
                return "background-color: #fef9c3; color: black"

            styled = promo_df.style.apply(
                lambda r: [_style_days(r["shelf_remaining_days"]) if c == "shelf_remaining_days" else "" for c in promo_df.columns],
                axis=1,
            )
            st.dataframe(styled, use_container_width=True, key="inv_promo_table")

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Section 4: Near-Expiry Alert (kept from original)
    # -----------------------------------------------------------------------
    st.markdown("#### Near-Expiry Alert (≤90 days)")
    near_df = near_expiry_table(data["orders"], max_rows=80)
    if near_df.empty:
        st.info("No near-expiry items in the current dataset.")
    else:
        styled = near_df.style.apply(
            lambda r: [f"background-color: {r['bucket_color']}; color: black" for _ in r],
            axis=1,
        )
        st.dataframe(styled, use_container_width=True, key="inv_near_table")

    st.markdown("<br>", unsafe_allow_html=True)

    # Client breakdown (kept from original)
    st.plotly_chart(
        client_breakdown_chart(demand_split_by_client(scenario_mult)),
        use_container_width=True,
        key="inv_client_breakdown",
    )
