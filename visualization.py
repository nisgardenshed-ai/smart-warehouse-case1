"""
visualization.py
All Plotly-based charts for the Pharma Flu Logistics Optimizer.

UI language: English only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from clustering import PickingResult, ShipmentResult
from data_generator import (
    TEMP_COLD,
    TEMP_FROZEN,
    TEMP_ROOM,
    TIER_MILD_OTC,
    TIER_MODERATE_RX,
    TIER_NON_FLU,
    TIER_SEVERE_HOSP,
    NEAR_EXPIRY_THRESHOLD_DAYS,
)
from forecast import ForecastResult
from tooltip import GLOSSARY


# Color palettes
TEMP_COLORS = {
    TEMP_ROOM:   "#FFA94D",  # ambient orange
    TEMP_COLD:   "#3B82F6",  # cold blue
    TEMP_FROZEN: "#7C3AED",  # frozen purple
}
TIER_COLORS = {
    TIER_NON_FLU:        "#94A3B8",
    TIER_MILD_OTC:       "#22C55E",
    TIER_MODERATE_RX:    "#F59E0B",
    TIER_SEVERE_HOSP:    "#EF4444",
}
NEAR_EXPIRY_COLORS = {
    "red":    "#EF4444",   # <30 days
    "amber":  "#F59E0B",   # 30-60
    "yellow": "#FACC15",   # 60-90
    "green":  "#22C55E",   # >90
}
CHINA_CENTER = dict(lon=104, lat=35)
EUROPE_CENTER = dict(lon=10, lat=50)


# ---------------------------------------------------------------------------
# 2D warehouse map
# ---------------------------------------------------------------------------
def warehouse_2d(warehouse: pd.DataFrame, orders: pd.DataFrame, color_by: str = "Temperature") -> go.Figure:
    fig = go.Figure()
    if color_by == "Temperature":
        for t, color in TEMP_COLORS.items():
            sub = warehouse[warehouse["temp"] == t]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers",
                marker=dict(size=9, color=color, symbol="square", line=dict(color="black", width=0.5)),
                name=t, hovertemplate=f"<b>{t}</b><br>Location: %{{text}}<extra></extra>",
                text=sub["location_id"],
            ))
    elif color_by == "Zone":
        for zone, sub in warehouse.groupby("zone"):
            fig.add_trace(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers",
                marker=dict(size=9, symbol="square", line=dict(color="black", width=0.5)),
                name=zone, hovertemplate=f"<b>{zone}</b><br>%{{text}}<extra></extra>",
                text=sub["location_id"],
            ))
    else:  # Aisle
        for a, sub in warehouse.groupby("aisle"):
            fig.add_trace(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers",
                marker=dict(size=9, symbol="square"),
                name=f"Aisle {a}", text=sub["location_id"], hovertemplate="<b>%{text}</b><extra></extra>",
            ))
    # Order pickpoints
    if not orders.empty:
        fig.add_trace(go.Scatter(
            x=orders["loc_x"], y=orders["loc_y"], mode="markers",
            marker=dict(size=4, color="rgba(0,0,0,0.45)"),
            name="Order picks", hoverinfo="skip",
        ))
    fig.update_layout(
        title=f"Warehouse 2D Map — color by {color_by}",
        xaxis_title="X (m)", yaxis_title="Y (m)",
        template="plotly_white", height=520, legend_title=color_by,
    )
    return fig


# ---------------------------------------------------------------------------
# 3D warehouse map
# ---------------------------------------------------------------------------
def warehouse_3d(warehouse: pd.DataFrame, color_by: str = "Temperature") -> go.Figure:
    if color_by == "Temperature":
        colors = warehouse["temp"].map(TEMP_COLORS).fillna("#94A3B8")
    else:
        colors = warehouse["zone"].map({"Ambient": "#FFA94D", "Cold A": "#3B82F6", "Cold B": "#60A5FA", "Frozen": "#7C3AED"}).fillna("#94A3B8")
    fig = go.Figure(data=[go.Scatter3d(
        x=warehouse["x"], y=warehouse["y"], z=warehouse["aisle"],
        mode="markers",
        marker=dict(size=6, color=colors, line=dict(color="black", width=0.3)),
        text=warehouse["location_id"] + " (" + warehouse["temp"] + ")",
        hovertemplate="<b>%{text}</b><extra></extra>",
    )])
    fig.update_layout(
        title=f"Warehouse 3D Map — color by {color_by}",
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Aisle"),
        template="plotly_white", height=600,
    )
    return fig


# ---------------------------------------------------------------------------
# China regional flu choropleth
# ---------------------------------------------------------------------------
def regional_outbreak_map(outbreak: pd.DataFrame, month: int | None = None) -> go.Figure:
    fig = go.Figure()
    # Use the seasonal-aware score so the map actually changes with month
    color_col = "effective_outbreak" if "effective_outbreak" in outbreak.columns else "outbreak_score"
    season_mult = float(outbreak["seasonal_multiplier"].iloc[0]) if "seasonal_multiplier" in outbreak.columns else 1.0

    month_label = ""
    if month is not None:
        month_names = ["", "January", "February", "March", "April", "May", "June",
                       "July", "August", "September", "October", "November", "December"]
        month_label = f" — {month_names[month]} (season x{season_mult:.2f})"

    # Bubble size = base demand, color = effective outbreak
    fig.add_trace(go.Scattergeo(
        lon=outbreak["lon"], lat=outbreak["lat"],
        text=outbreak["region"],
        mode="markers",
        marker=dict(
            size=outbreak["base_demand"],
            sizemode="area", sizeref=2.0 * max(outbreak["base_demand"]) / (60.0 ** 2),
            sizemin=10,
            color=outbreak[color_col],
            colorscale="YlOrRd",  # Yellow (low) -> Orange -> Red (high)
            cmin=0, cmax=1,
            colorbar=dict(title="Effective<br>Outbreak<br>(0-1)"),
            line=dict(color="black", width=0.6),
            opacity=0.85,
        ),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Effective outbreak: %{marker.color:.2f}<br>"
            "Base demand: %{marker.size}<br>"
            "Season mult: " + f"{season_mult:.2f}"
            "<extra></extra>"
        ),
        name="Region",
    ))
    fig.update_geos(
        center=CHINA_CENTER, projection_scale=3.4,
        showcountries=True, countrycolor="lightgray",
        showland=True, landcolor="#FAFAFA",
        lataxis_range=[18, 54], lonaxis_range=[73, 135],
    )
    fig.update_layout(
        title=f"China Regional Flu Outbreak — Seasonal View{month_label}",
        template="plotly_white", height=560,
    )
    return fig


# ---------------------------------------------------------------------------
# Shipment geo-map
# ---------------------------------------------------------------------------
def shipment_map(sr: ShipmentResult, dc_lat: float = 30.55, dc_lon: float = 114.30) -> go.Figure:
    """Geo map of shipment waves: one colored line per wave from DC to destination,
    grouped by temperature tier, plus a destination cluster per tier."""
    fig = go.Figure()

    if not sr.waves:
        # Still draw the DC for orientation
        fig.add_trace(go.Scattergeo(
            lon=[dc_lon], lat=[dc_lat], mode="markers",
            marker=dict(size=18, color="gold", symbol="star", line=dict(color="black", width=1)),
            name="Distribution Center",
        ))
        fig.update_geos(
            center=CHINA_CENTER, projection_scale=3.4,
            showcountries=True, countrycolor="lightgray",
            lataxis_range=[18, 54], lonaxis_range=[73, 135],
        )
        fig.update_layout(title="Shipment Waves Map (no data yet)", template="plotly_white", height=560)
        return fig

    # Group waves by temperature tier
    tiers = [
        (TEMP_ROOM,   "Ambient (15-25C)",  "#FFA94D", "solid"),
        (TEMP_COLD,   "Cold Chain (2-8C)",  "#3B82F6", "dash"),
        (TEMP_FROZEN, "Frozen (-20C)",     "#7C3AED", "dot"),
    ]

    # Per-tier: build line segments and a destination cluster
    for temp_key, label, color, dash in tiers:
        tier_waves = [w for w in sr.waves if w.temp == temp_key]
        if not tier_waves:
            continue
        # All line segments for this tier
        line_lons, line_lats = [], []
        for w in tier_waves:
            line_lons.extend([dc_lon, w.dest_lon, None])
            line_lats.extend([dc_lat, w.dest_lat, None])
        # Build hover text per segment
        hover_texts = []
        for w in tier_waves:
            seg_text = (
                f"<b>{w.wave_id}</b><br>"
                f"Tier: {label}<br>"
                f"Region: {w.region}<br>"
                f"Orders: {len(w.order_ids)}<br>"
                f"Pallets: {w.n_pallets:.1f}<br>"
                f"Distance: {w.distance_km:.0f} km<br>"
                f"Transit: {w.transit_days:.2f} d<br>"
                f"Cost: {w.cost_cny:,.0f} CNY<br>"
                f"Next-day: {'Yes' if w.next_day else 'No'}"
                f"<extra></extra>"
            )
            hover_texts.extend([seg_text, seg_text, None])
        fig.add_trace(go.Scattergeo(
            lon=line_lons, lat=line_lats,
            mode="lines",
            line=dict(width=2, color=color, dash=dash),
            name=f"{label} route ({len(tier_waves)} waves)",
            hoverinfo="text", text=hover_texts,
        ))
        # Destination cluster for this tier
        fig.add_trace(go.Scattergeo(
            lon=[w.dest_lon for w in tier_waves],
            lat=[w.dest_lat for w in tier_waves],
            mode="markers",
            marker=dict(
                size=[max(6, min(18, w.n_pallets * 0.8)) for w in tier_waves],
                color=color,
                symbol="circle",
                line=dict(color="black", width=0.5),
                opacity=0.75,
            ),
            name=f"{label} destination",
            hovertext=[
                f"<b>{w.wave_id}</b><br>Region: {w.region}<br>Pallets: {w.n_pallets:.1f}"
                for w in tier_waves
            ],
            hoverinfo="text",
        ))

    # Distribution Center marker (drawn last so it sits on top)
    fig.add_trace(go.Scattergeo(
        lon=[dc_lon], lat=[dc_lat], mode="markers",
        marker=dict(size=20, color="gold", symbol="star", line=dict(color="black", width=1.5)),
        name="Distribution Center (DC)",
        hovertemplate="<b>Wuhan DC</b><br>Hub for all shipment waves<extra></extra>",
    ))

    fig.update_geos(
        center=CHINA_CENTER, projection_scale=3.4,
        showcountries=True, countrycolor="lightgray",
        showland=True, landcolor="#FAFAFA",
        lataxis_range=[18, 54], lonaxis_range=[73, 135],
    )
    fig.update_layout(
        title=(
            f"Shipment Waves Map — {sr.n_waves} waves, "
            f"{sr.total_km:,.0f} km, "
            f"{sr.next_day_compliance_pct:.1f}% next-day"
        ),
        template="plotly_white", height=600,
        legend=dict(
            title=dict(text="Legend"),
            orientation="v", x=0.01, y=0.99, xanchor="left", yanchor="top",
            bgcolor="rgba(255,255,255,0.85)", bordercolor="lightgray", borderwidth=1,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# SKU demand bar with 95% CI error bars
# ---------------------------------------------------------------------------
def sku_demand_chart(forecasts: list[ForecastResult], top_k: int = 15) -> go.Figure:
    forecasts = sorted(forecasts, key=lambda f: f.daily_forecast.sum(), reverse=True)[:top_k]
    names = [f.sku_name for f in forecasts]
    means = [float(f.daily_forecast.mean()) for f in forecasts]
    lows = [float(f.ci_low.mean()) for f in forecasts]
    highs = [float(f.ci_high.mean()) for f in forecasts]
    err_minus = [max(0.0, m - l) for m, l in zip(means, lows)]
    err_plus = [max(0.0, h - m) for m, h in zip(means, highs)]
    colors = [TIER_COLORS.get(f.tier, "#94A3B8") for f in forecasts]
    fig = go.Figure(go.Bar(
        x=means, y=names, orientation="h",
        error_x=dict(type="data", array=err_plus, arrayminus=err_minus, color="rgba(0,0,0,0.4)"),
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>Mean: %{x:.1f}<br>95%% CI: ±%{error_x.array}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Top {len(names)} SKU Daily Demand with 95% CI",
        xaxis_title="Daily Demand (lines)", yaxis_title="",
        template="plotly_white", height=520,
    )
    return fig


# ---------------------------------------------------------------------------
# Client-type breakdown
# ---------------------------------------------------------------------------
def client_breakdown_chart(split_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        split_df, x="client", y="daily_demand", color="tier",
        color_discrete_map=TIER_COLORS,
        barmode="group",
        title="Expected Daily Demand by Client & Flu Tier",
    )
    fig.update_layout(template="plotly_white", height=460)
    return fig


# ---------------------------------------------------------------------------
# Cold cost heatmap by region
# ---------------------------------------------------------------------------
def cold_cost_heatmap(outbreak: pd.DataFrame) -> go.Figure:
    df = outbreak.copy()
    df["cold_cost_index"] = (df["outbreak_score"] * 1000.0 * (1.0 + df["base_demand"] / 100.0)).round(1)
    fig = go.Figure(go.Bar(
        x=df["region"], y=df["cold_cost_index"],
        marker=dict(
            color=df["cold_cost_index"],
            colorscale="Blues",
            showscale=True,
            colorbar=dict(title="Cold-cost<br>index"),
        ),
        hovertemplate="<b>%{x}</b><br>Cold-cost index: %{y:.1f}<extra></extra>",
    ))
    fig.update_layout(
        title="Regional Cold-Chain Cost Pressure",
        xaxis_title="", yaxis_title="Cold-cost index",
        template="plotly_white", height=460,
    )
    return fig


# ---------------------------------------------------------------------------
# Near-expiry color-coded table
# ---------------------------------------------------------------------------
def near_expiry_table(orders: pd.DataFrame, max_rows: int = 50) -> pd.DataFrame:
    if orders.empty:
        return pd.DataFrame()
    near = orders[orders["shelf_remaining_days"] <= NEAR_EXPIRY_THRESHOLD_DAYS].copy()
    near = near.sort_values("shelf_remaining_days").head(max_rows)

    def _color(days: int) -> str:
        if days < 30:
            return "red"
        if days < 60:
            return "amber"
        if days < 90:
            return "yellow"
        return "green"

    near["bucket"] = near["shelf_remaining_days"].apply(_color)
    near["bucket_color"] = near["bucket"].map(NEAR_EXPIRY_COLORS)
    return near[["order_id", "sku_name", "tier", "client", "shelf_remaining_days", "case_value", "bucket", "bucket_color"]]


# ---------------------------------------------------------------------------
# Batch / wave size histogram
# ---------------------------------------------------------------------------
def batch_size_histogram(pr: PickingResult) -> go.Figure:
    if not pr.batches:
        return go.Figure().update_layout(title="No picking batches", template="plotly_white")
    sizes = [len(b.order_ids) for b in pr.batches]
    temps = [b.temp for b in pr.batches]
    fig = px.histogram(
        x=sizes, color=temps, nbins=20,
        color_discrete_map=TEMP_COLORS,
        title="Picking Batch Size Distribution",
    )
    fig.update_layout(xaxis_title="Orders per Batch", yaxis_title="Count", template="plotly_white", height=440)
    return fig


def wave_size_histogram(sr: ShipmentResult) -> go.Figure:
    if not sr.waves:
        return go.Figure().update_layout(title="No shipment waves", template="plotly_white")
    sizes = [w.n_pallets for w in sr.waves]
    temps = [w.temp for w in sr.waves]
    fig = px.histogram(
        x=sizes, color=temps, nbins=20,
        color_discrete_map=TEMP_COLORS,
        title="Shipment Wave Size Distribution (pallets)",
    )
    fig.update_layout(xaxis_title="Pallets per Wave", yaxis_title="Count", template="plotly_white", height=440)
    return fig


# ---------------------------------------------------------------------------
# Picking density heatmap
# ---------------------------------------------------------------------------
def picking_density_heatmap(orders: pd.DataFrame) -> go.Figure:
    if orders.empty:
        return go.Figure().update_layout(title="No orders to plot", template="plotly_white")
    fig = px.density_heatmap(
        orders, x="loc_x", y="loc_y", nbinsx=30, nbinsy=20,
        color_continuous_scale="YlOrRd",
        title="Picking Density Heatmap",
    )
    fig.update_layout(xaxis_title="X (m)", yaxis_title="Y (m)", template="plotly_white", height=460)
    return fig


# ---------------------------------------------------------------------------
# Cluster quality charts
# ---------------------------------------------------------------------------
def cluster_quality_chart(pr: PickingResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Silhouette", "Calinski-Harabasz (norm)"],
        y=[pr.silhouette, min(1.0, pr.calinski_harabasz / 1000.0)],
        marker_color=["#3B82F6", "#10B981"],
        text=[f"{pr.silhouette:.3f}", f"{pr.calinski_harabasz:.1f}"],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Cluster Quality — {pr.algorithm}",
        yaxis_title="Score (Calinski-Harabasz normalized to 0-1)",
        template="plotly_white", height=380, yaxis_range=[0, 1.1],
    )
    return fig


# ---------------------------------------------------------------------------
# Forecast line chart
# ---------------------------------------------------------------------------
def forecast_line_chart(forecasts: list[ForecastResult], top_k: int = 5) -> go.Figure:
    forecasts = sorted(forecasts, key=lambda f: f.daily_forecast.sum(), reverse=True)[:top_k]
    fig = go.Figure()
    for f in forecasts:
        color = TIER_COLORS.get(f.tier, "#94A3B8")
        x = list(range(len(f.daily_forecast)))
        fig.add_trace(go.Scatter(
            x=x, y=f.daily_forecast, mode="lines+markers", name=f.sku_name,
            line=dict(color=color, width=2),
            marker=dict(size=4),
        ))
        fig.add_trace(go.Scatter(
            x=x + x[::-1],
            y=list(f.ci_high) + list(f.ci_low[::-1]),
            fill="toself", showlegend=False,
            line=dict(color="rgba(0,0,0,0)"),
            fillcolor=color.replace(")", ", 0.15)").replace("rgb", "rgba") if color.startswith("rgb") else "rgba(100,116,139,0.15)",
            hoverinfo="skip",
        ))
    fig.update_layout(
        title=f"Top {len(forecasts)} SKU Demand Forecast with 95% CI",
        xaxis_title="Day", yaxis_title="Daily Demand",
        template="plotly_white", height=480,
    )
    return fig


# ---------------------------------------------------------------------------
# Seasonal curve
# ---------------------------------------------------------------------------
def seasonal_curve(month: int) -> go.Figure:
    days = list(range(1, 366))
    from forecast import seasonal_multiplier
    vals = [seasonal_multiplier(d) for d in days]
    fig = go.Figure(go.Scatter(x=days, y=vals, mode="lines", line=dict(color="#EF4444", width=2.5)))
    fig.add_vline(x=15, line_dash="dash", line_color="gray", annotation_text="Jan 15 peak")
    fig.update_layout(
        title="China Flu Seasonal Multiplier (1.0=baseline, 2.0=peak)",
        xaxis_title="Day of year", yaxis_title="Seasonal multiplier",
        template="plotly_white", height=380,
    )
    return fig


# ---------------------------------------------------------------------------
# ML vs Random comparison
# ---------------------------------------------------------------------------
def ml_vs_random_chart(ai_dist: float, rand_dist: float, ai_cost: float, rand_cost: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="AI Optimized", x=["Distance (m)", "Cost (CNY)"], y=[ai_dist, ai_cost], marker_color="#3B82F6"))
    fig.add_trace(go.Bar(name="Random Baseline", x=["Distance (m)", "Cost (CNY)"], y=[rand_dist, rand_cost], marker_color="#94A3B8"))
    fig.update_layout(
        title="AI Optimized vs Random Baseline",
        barmode="group", template="plotly_white", height=420,
    )
    return fig


# ---------------------------------------------------------------------------
# Bin-level inventory heatmap (aggregated by location)
# ---------------------------------------------------------------------------
def bin_inventory_heatmap(orders: pd.DataFrame, warehouse: pd.DataFrame) -> go.Figure:
    if orders.empty:
        return go.Figure().update_layout(title="No orders to plot", template="plotly_white")
    bin_agg = orders.groupby("location_id").agg(
        total_qty=("qty", "sum"),
        total_value=("case_value", "sum"),
        n_skus=("sku_id", "nunique"),
    ).reset_index()
    merged = warehouse.merge(bin_agg, on="location_id", how="left")
    merged["total_qty"] = merged["total_qty"].fillna(0)
    merged["utilization"] = (merged["total_qty"] / merged["total_qty"].max() * 100).fillna(0)

    fig = px.scatter(
        merged, x="x", y="y",
        color="total_qty", size="total_qty",
        color_continuous_scale="YlOrRd",
        hover_data=["location_id", "zone", "total_qty", "n_skus"],
        title="Bin-Level Inventory Heatmap (Qty per Location)",
    )
    fig.update_layout(
        xaxis_title="X (m)", yaxis_title="Y (m)",
        template="plotly_white", height=520,
    )
    return fig


# ---------------------------------------------------------------------------
# SKU category distribution (Western / TCM / Device)
# ---------------------------------------------------------------------------
def sku_category_chart(orders: pd.DataFrame) -> go.Figure:
    if orders.empty or "category" not in orders.columns:
        return go.Figure().update_layout(title="No category data", template="plotly_white")
    cat_df = orders.groupby("category").agg(
        sku_count=("sku_id", "nunique"),
        total_value=("case_value", "sum"),
    ).reset_index()
    colors = {"Western": "#3B82F6", "TCM": "#22C55E", "Device": "#F59E0B"}
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cat_df["category"], y=cat_df["sku_count"],
        name="SKU Count", marker_color=[colors.get(c, "#94A3B8") for c in cat_df["category"]],
        text=cat_df["sku_count"], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        x=cat_df["category"], y=cat_df["total_value"],
        name="Total Value (CNY)", marker_color=[colors.get(c, "#94A3B8") for c in cat_df["category"]],
        text=[f"{v:,.0f}" for v in cat_df["total_value"]], textposition="outside",
        yaxis="y2",
    ))
    fig.update_layout(
        title="Inventory by SKU Category",
        barmode="group",
        template="plotly_white", height=440,
        yaxis=dict(title="SKU Count"),
        yaxis2=dict(title="Total Value (CNY)", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Temperature zone inventory breakdown
# ---------------------------------------------------------------------------
def temp_zone_inventory_chart(orders: pd.DataFrame) -> go.Figure:
    if orders.empty:
        return go.Figure().update_layout(title="No orders", template="plotly_white")
    temp_df = orders.groupby("temp").agg(
        sku_count=("sku_id", "nunique"),
        total_qty=("qty", "sum"),
        total_value=("case_value", "sum"),
    ).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Pie(
        labels=temp_df["temp"], values=temp_df["total_value"],
        hole=0.5,
        marker_colors=[TEMP_COLORS.get(t, "#94A3B8") for t in temp_df["temp"]],
        name="By Value",
    ))
    fig.update_layout(
        title="Inventory Value by Temperature Zone",
        template="plotly_white", height=440,
        annotations=[dict(text="Value", x=0.5, y=0.5, font_size=18, showarrow=False)],
    )
    return fig


# ---------------------------------------------------------------------------
# Inventory turnover distribution
# ---------------------------------------------------------------------------
def turnover_distribution_chart(orders: pd.DataFrame) -> go.Figure:
    if orders.empty:
        return go.Figure().update_layout(title="No orders", template="plotly_white")
    # Synthetic turnover = shelf_remaining * 0.22
    orders = orders.copy()
    orders["turnover_days"] = (orders["shelf_remaining_days"] * 0.22).round(0)
    fig = px.histogram(
        orders, x="turnover_days", color="temp",
        color_discrete_map=TEMP_COLORS,
        nbins=30,
        title="Inventory Turnover Days Distribution (Synthetic)",
    )
    fig.update_layout(
        xaxis_title="Estimated Turnover Days",
        yaxis_title="Order Lines",
        template="plotly_white", height=440,
    )
    return fig


# ---------------------------------------------------------------------------
# Glossary tab
# ---------------------------------------------------------------------------
def render_glossary() -> None:
    import streamlit as st
    cols = st.columns(2)
    items = list(GLOSSARY.items())
    half = (len(items) + 1) // 2
    for i, (term, defn) in enumerate(items):
        col = cols[0] if i < half else cols[1]
        with col:
            st.markdown(f"**{term}** — {defn}")
