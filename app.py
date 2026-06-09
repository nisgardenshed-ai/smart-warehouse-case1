"""
app.py
Pharma Flu Logistics Optimizer — Manager Dashboard

Run with: streamlit run app.py
"""
from __future__ import annotations

import io
import json
import math
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clustering import (
    PickingResult,
    ShipmentResult,
    ShipmentWave,
    run_picking_clustering,
    run_shipment_clustering,
)
from data_generator import (
    CLIENT_HOSPITAL,
    CLIENT_PHARMACY,
    CLIENT_PRIMARY,
    TEMP_COLD,
    TEMP_FROZEN,
    TEMP_ROOM,
    build_catalog,
    build_warehouse_layout,
    generate_orders,
)
from forecast import (
    PRESETS,
    apply_history_calibration,
    auto_demand_order_count,
    demand_split_by_client,
    fte_calculation,
    forecast_sku_demand,
    forecast_summary_table,
    outbreak_dataframe,
    seasonal_multiplier,
)
from metrics import (
    compare_kpis,
    forecast_kpis,
    inventory_kpis,
    labor_kpis,
    ml_kpis,
    peak_compare_kpis,
    picking_kpis,
    to_dict,
    transport_kpis,
)
from tooltip import GLOSSARY, TOOLTIPS, render_help_panel
from visualization import (
    batch_size_histogram,
    client_breakdown_chart,
    cluster_quality_chart,
    cold_cost_heatmap,
    forecast_line_chart,
    ml_vs_random_chart,
    near_expiry_table,
    picking_density_heatmap,
    regional_outbreak_map,
    seasonal_curve,
    shipment_map,
    sku_demand_chart,
    wave_size_histogram,
    warehouse_2d,
    warehouse_3d,
    render_glossary,
)

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Pharma app — Warehouse Ops",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CNY_PER_EUR = 7.8

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
.kpi-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 24px;
    border: 1px solid #f0f0f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.kpi-label {
    font-size: 12px;
    font-weight: 500;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.kpi-value {
    font-size: 36px;
    font-weight: 600;
    color: #111827;
    line-height: 1.15;
    margin: 8px 0 4px 0;
}
.kpi-delta {
    font-size: 13px;
    font-weight: 500;
}
.kpi-delta-up { color: #dc2626; }
.kpi-delta-down { color: #16a34a; }
.info-card {
    background: #f9fafb;
    border-radius: 14px;
    padding: 28px;
    border: 1px solid #e5e7eb;
    margin-bottom: 24px;
}
.pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.pill-ambient { background: #fef3c7; color: #92400e; }
.pill-cold { background: #dbeafe; color: #1e40af; }
.pill-frozen { background: #ede9fe; color: #5b21b6; }
.pill-low { background: #d1fae5; color: #065f46; }
.pill-med { background: #ffedd5; color: #9a3412; }
.pill-high { background: #fee2e2; color: #991b1b; }
.pill-yes { background: #d1fae5; color: #065f46; }
.pill-no { background: #fee2e2; color: #991b1b; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_currency(amount_cny: float, currency: str) -> float:
    return amount_cny / CNY_PER_EUR if currency == "EUR" else amount_cny


def _format_money(amount_cny: float, currency: str) -> str:
    return f"{_to_currency(amount_cny, currency):,.2f} {currency}"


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
                    This is the control-tower view. It tells a warehouse manager whether today's order volume, labor capacity, inventory health, and exception load can still meet service expectations.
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
# Scenario presets
# ---------------------------------------------------------------------------
SCENARIO_PRESETS: dict[str, dict] = {
    "Normal": {
        "n_orders": 500,
        "catalog_size": 80,
        "near_expiry_pct": 4.8,
        "random_seed": 42,
        "client_hosp": 30,
        "client_pharm": 50,
        "client_primary": 20,
        "include_pediatric": True,
        "horizon": 30,
        "month": 7,
        "scenario_mult": 1.0,
        "n_resamples": 200,
        "auto_demand": False,
        "pick_algo": "KMeans",
        "n_clusters": 12,
        "fte_permanent": 12,
        "fte_temp": 4,
        "cart_capacity": 80,
        "use_robust": True,
        "route_algo": "Clarke-Wright",
        "auto_grid": False,
        "max_cold_days": 1.5,
        "max_truck_pallets": 24,
        "wave_algo": "HDBSCAN",
        "strict_3_tier": True,
        "cold_premium": 1.6,
    },
    "Peak": {
        "n_orders": 1000,
        "catalog_size": 80,
        "near_expiry_pct": 4.8,
        "random_seed": 42,
        "client_hosp": 30,
        "client_pharm": 50,
        "client_primary": 20,
        "include_pediatric": True,
        "horizon": 30,
        "month": 1,
        "scenario_mult": 2.0,
        "n_resamples": 200,
        "auto_demand": False,
        "pick_algo": "KMeans",
        "n_clusters": 16,
        "fte_permanent": 16,
        "fte_temp": 8,
        "cart_capacity": 80,
        "use_robust": True,
        "route_algo": "Clarke-Wright",
        "auto_grid": False,
        "max_cold_days": 1.5,
        "max_truck_pallets": 24,
        "wave_algo": "HDBSCAN",
        "strict_3_tier": True,
        "cold_premium": 1.6,
    },
    "Flu Season": {
        "n_orders": 1400,
        "catalog_size": 80,
        "near_expiry_pct": 4.8,
        "random_seed": 42,
        "client_hosp": 30,
        "client_pharm": 50,
        "client_primary": 20,
        "include_pediatric": True,
        "horizon": 30,
        "month": 1,
        "scenario_mult": 2.8,
        "n_resamples": 200,
        "auto_demand": False,
        "pick_algo": "KMeans",
        "n_clusters": 20,
        "fte_permanent": 20,
        "fte_temp": 12,
        "cart_capacity": 80,
        "use_robust": True,
        "route_algo": "Clarke-Wright",
        "auto_grid": False,
        "max_cold_days": 1.5,
        "max_truck_pallets": 24,
        "wave_algo": "HDBSCAN",
        "strict_3_tier": True,
        "cold_premium": 1.6,
    },
}

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
if "active_scenario" not in st.session_state:
    st.session_state.active_scenario = "Flu Season"

_current = st.session_state.active_scenario
_preset = SCENARIO_PRESETS[_current]
for k, v in _preset.items():
    st.session_state.setdefault(k, v)
    if st.session_state.get("_last_scenario") != _current:
        st.session_state[k] = v
st.session_state["_last_scenario"] = _current

st.session_state.setdefault("currency", "CNY")
st.session_state.setdefault("compare_random", True)
st.session_state.setdefault("use_3d", False)
st.session_state.setdefault("top_k", 15)


# ---------------------------------------------------------------------------
# Data computation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _compute_all(
    n_orders: int,
    catalog_size: int,
    near_expiry_pct: float,
    seed: int,
    client_hosp: int,
    client_pharm: int,
    client_primary: int,
    include_pediatric: bool,
    horizon: int,
    month: int,
    scenario_mult: float,
    n_resamples: int,
    auto_demand: bool,
    pick_algo: str,
    n_clusters: int,
    cart_capacity: int,
    use_robust: bool,
    route_algo: str,
    auto_grid: bool,
    max_cold_days: float,
    max_truck_pallets: int,
    wave_algo: str,
    strict_3_tier: bool,
    cold_premium: float,
    fte_perm: int,
    fte_temp: int,
):
    catalog = build_catalog(catalog_size, include_pediatric, seed)
    warehouse = build_warehouse_layout(num_locations=max(60, catalog_size), seed=seed)
    client_mix = (client_hosp, client_pharm, client_primary)
    orders = generate_orders(
        n_orders=n_orders,
        catalog=catalog,
        warehouse=warehouse,
        scenario_mult=scenario_mult,
        client_mix=client_mix,
        seed=seed,
    )
    if auto_demand:
        _outbreak = outbreak_dataframe()
        n_orders_eff = auto_demand_order_count(
            catalog=catalog,
            scenario_mult=scenario_mult,
            month=month,
            outbreak=_outbreak,
        )
        orders = generate_orders(
            n_orders=n_orders_eff,
            catalog=catalog,
            warehouse=warehouse,
            scenario_mult=scenario_mult,
            client_mix=client_mix,
            seed=seed + 1,
        )
    outbreak = outbreak_dataframe(month=month)
    forecasts = forecast_sku_demand(
        catalog, outbreak, scenario_mult, month, horizon, n_resamples, seed
    )
    picking = run_picking_clustering(
        orders=orders,
        algorithm=pick_algo,
        n_clusters=n_clusters,
        use_robust=use_robust,
        cart_capacity=cart_capacity,
        route_algo=route_algo,
        auto_grid=auto_grid,
        seed=seed,
    )
    shipment = run_shipment_clustering(
        orders=orders,
        algorithm=wave_algo,
        max_cold_transit_days=max_cold_days,
        max_truck_pallets=max_truck_pallets,
        cold_premium=cold_premium,
        strict_3_tier=strict_3_tier,
        seed=seed,
    )
    fte = fte_calculation(
        total_demand=float(orders["qty"].sum()),
        fte_permanent=fte_perm,
        fte_temp=fte_temp,
    )
    fte["fte_permanent"] = fte_perm
    fte["fte_temp"] = fte_temp
    return {
        "catalog": catalog,
        "warehouse": warehouse,
        "orders": orders,
        "outbreak": outbreak,
        "forecasts": forecasts,
        "picking": picking,
        "shipment": shipment,
        "fte": fte,
    }


def _get_params():
    return {
        "n_orders": st.session_state.n_orders,
        "catalog_size": st.session_state.catalog_size,
        "near_expiry_pct": st.session_state.near_expiry_pct,
        "seed": st.session_state.random_seed,
        "client_hosp": st.session_state.client_hosp,
        "client_pharm": st.session_state.client_pharm,
        "client_primary": st.session_state.client_primary,
        "include_pediatric": st.session_state.include_pediatric,
        "horizon": st.session_state.horizon,
        "month": st.session_state.month,
        "scenario_mult": st.session_state.scenario_mult,
        "n_resamples": st.session_state.n_resamples,
        "auto_demand": st.session_state.auto_demand,
        "pick_algo": st.session_state.pick_algo,
        "n_clusters": st.session_state.n_clusters,
        "cart_capacity": st.session_state.cart_capacity,
        "use_robust": st.session_state.use_robust,
        "route_algo": st.session_state.route_algo,
        "auto_grid": st.session_state.auto_grid,
        "max_cold_days": st.session_state.max_cold_days,
        "max_truck_pallets": st.session_state.max_truck_pallets,
        "wave_algo": st.session_state.wave_algo,
        "strict_3_tier": st.session_state.strict_3_tier,
        "cold_premium": st.session_state.cold_premium,
        "fte_perm": st.session_state.fte_permanent,
        "fte_temp": st.session_state.fte_temp,
    }


# Compute current scenario
_params = _get_params()
data = _compute_all(**_params)

# Compute Normal baseline
_normal_preset = SCENARIO_PRESETS["Normal"].copy()
_normal_preset["fte_perm"] = _normal_preset.pop("fte_permanent")
_normal_preset["fte_temp"] = _normal_preset.pop("fte_temp")
_normal_preset["seed"] = _normal_preset.pop("random_seed")
baseline = _compute_all(**_normal_preset)

# KPIs
pk = picking_kpis(data["picking"])
tk = transport_kpis(data["shipment"])
ik = inventory_kpis(data["orders"], st.session_state.scenario_mult)
lk = labor_kpis(data["fte"])
mk = ml_kpis(data["picking"])
fk = forecast_kpis(data["forecasts"], st.session_state.horizon)

pk_base = picking_kpis(baseline["picking"])
tk_base = transport_kpis(baseline["shipment"])
ik_base = inventory_kpis(baseline["orders"], 1.0)
lk_base = labor_kpis(baseline["fte"])


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------
def dashboard_page():
    scenario = st.session_state.active_scenario
    st.title("Dashboard")

    c1, c2 = st.columns([0.7, 0.3], gap="large")
    with c1:
        st.caption("Acute respiratory demand. Cold-chain doubles, priority orders climb.")
    with c2:
        st.markdown(
            f'<div style="text-align:right;"><span style="background:#111827;color:white;padding:6px 16px;border-radius:8px;font-size:13px;font-weight:500;">Scenario · {scenario}</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    _info_card(
        "How this page works",
        key_signals=[
            "Orders and priority share — Show how much demand is entering the operation and how much must jump the normal queue.",
            "Picking hours and labor load — Compare required work against available shift capacity before waves slip.",
            "Exceptions — Highlight low inventory, expiry pressure, QA holds, and overloaded shifts that need a decision.",
        ],
        how_to_use=[
            "Start with exceptions — Resolve urgent items first because they are most likely to delay dispatch or create compliance risk.",
            "Check the worst shift — If utilization is high, move workers, split a wave, or delay low-priority ambient work.",
            "Use scenarios — Switch Normal, Peak, or Flu Season in the sidebar to explain how stress changes the operation.",
        ],
    )

    # KPI cards
    total_orders = len(data["orders"])
    total_orders_base = len(baseline["orders"])
    orders_delta = ((total_orders - total_orders_base) / max(total_orders_base, 1)) * 100

    priority_mask = data["orders"]["temp"] != TEMP_ROOM
    priority_pct = float(priority_mask.mean() * 100)
    priority_base_mask = baseline["orders"]["temp"] != TEMP_ROOM
    priority_pct_base = float(priority_base_mask.mean() * 100)
    priority_delta = priority_pct - priority_pct_base

    est_hours = sum(b.estimated_minutes for b in data["picking"].batches) / 60.0
    est_hours_base = sum(b.estimated_minutes for b in baseline["picking"].batches) / 60.0
    hours_delta = ((est_hours - est_hours_base) / max(est_hours_base, 1)) * 100

    exceptions = (
        ik.near_expiry_items
        + (1 if lk.staff_gap_pct > 10 else 0)
        + (1 if pk.temperature_compliance_pct < 95 else 0)
        + (1 if tk.next_day_compliance_pct < 80 else 0)
    )
    exceptions_base = (
        ik_base.near_expiry_items
        + (1 if lk_base.staff_gap_pct > 10 else 0)
        + (1 if pk_base.temperature_compliance_pct < 95 else 0)
        + (1 if tk_base.next_day_compliance_pct < 80 else 0)
    )
    exc_delta = ((exceptions - exceptions_base) / max(exceptions_base, 1)) * 100

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        _kpi_card("Total orders", f"{total_orders}", orders_delta)
    with kpi_cols[1]:
        _kpi_card("Priority share", f"{priority_pct:.0f}%", priority_delta)
    with kpi_cols[2]:
        _kpi_card("Est picking hours", f"{est_hours:.1f}", hours_delta)
    with kpi_cols[3]:
        _kpi_card("Exceptions", f"{exceptions}", exc_delta)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row
    chart_cols = st.columns(2)
    with chart_cols[0]:
        progress = min(100, max(0, pk.revised_efficiency_score))
        fig = go.Figure(
            go.Pie(
                values=[progress, 100 - progress],
                labels=["Sorted", "Remaining"],
                hole=0.65,
                marker_colors=["#92400e", "#fef3c7"],
                textinfo="none",
                hoverinfo="label+percent",
            )
        )
        fig.update_layout(
            title=dict(text="Sorting progress", font=dict(size=14)),
            annotations=[
                dict(
                    text=f"{progress:.0f}%",
                    x=0.5,
                    y=0.5,
                    font_size=28,
                    font_color="#111827",
                    showarrow=False,
                )
            ],
            template="plotly_white",
            height=360,
            showlegend=False,
            margin=dict(t=40, b=20, l=20, r=20),
        )
        st.plotly_chart(fig, use_container_width=True, key="dash_sort_donut")

    with chart_cols[1]:
        total_fte = lk.fte_total
        shift_load = [total_fte * 0.40, total_fte * 0.35, total_fte * 0.25]
        shift_capacity = [s * 35 for s in shift_load]
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Assigned FTE",
                x=["Morning", "Afternoon", "Night"],
                y=shift_load,
                marker_color="#92400e",
                text=[f"{v:.0f}" for v in shift_load],
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Capacity (lines/hr)",
                x=["Morning", "Afternoon", "Night"],
                y=shift_capacity,
                marker_color="#d1fae5",
                text=[f"{v:.0f}" for v in shift_capacity],
                textposition="outside",
            )
        )
        fig.update_layout(
            title=dict(text="Labor load by shift", font=dict(size=14)),
            barmode="group",
            template="plotly_white",
            height=360,
            yaxis_title="Workers / Lines per hour",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=60, b=20, l=20, r=20),
        )
        st.plotly_chart(fig, use_container_width=True, key="dash_labor_shift")

    st.plotly_chart(
        regional_outbreak_map(data["outbreak"], month=st.session_state.month),
        use_container_width=True,
        key="dash_outbreak",
    )
    st.plotly_chart(
        forecast_line_chart(data["forecasts"], top_k=5),
        use_container_width=True,
        key="dash_forecast_line",
    )


# ---------------------------------------------------------------------------
# Page: Wave Planning
# ---------------------------------------------------------------------------
def wave_planning_page():
    st.title("Wave Planning")
    st.caption("Orders grouped by destination + temperature class. Click a row to inspect the route.")
    st.divider()

    _info_card(
        "How this page works",
        key_signals=[
            "Risk — High-risk waves are likely to overrun their time window and may need splitting or extra workers.",
            "Temperature class — Cold-chain waves need stricter handling, temperature records, and faster handover.",
            "Zones and duration — More zones and longer duration usually mean more walking, more coordination, and greater delay risk.",
        ],
        how_to_use=[
            "Click a wave — Inspect why the batch was grouped and where it is going on the route map.",
            "Prioritize constrained work — Release critical, cold-chain, and FEFO-sensitive waves before low-risk ambient waves.",
            "Split heavy waves — If a wave is high risk, reduce the batch size or add labor before releasing it to picking.",
        ],
    )

    waves = data["shipment"].waves
    rows: list[dict] = []
    for w in waves[:50]:
        wave_orders = data["orders"][data["orders"]["order_id"].isin(w.order_ids)]
        n_orders = len(wave_orders)
        n_skus = wave_orders["sku_id"].nunique() if not wave_orders.empty else 0
        est_min = n_orders * 3.5
        hours = int(est_min // 60)
        mins = int(est_min % 60)
        duration = f"{hours}h {mins}m" if hours > 0 else f"{mins}m"
        workers = max(1, math.ceil(w.n_pallets / 3))
        zones = "A" if TEMP_ROOM in w.temp else "B+C" if TEMP_COLD in w.temp else "D"
        if w.transit_days > 1.5 or TEMP_FROZEN in w.temp:
            risk = "High"
        elif w.transit_days > 1.0 or TEMP_COLD in w.temp:
            risk = "Med"
        else:
            risk = "Low"
        rows.append(
            {
                "wave_id": w.wave_id,
                "region": w.region,
                "orders": n_orders,
                "skus": n_skus,
                "zones": zones,
                "duration": duration,
                "workers": workers,
                "temp": w.temp,
                "risk": risk,
                "pallets": w.n_pallets,
                "distance_km": w.distance_km,
                "transit_days": w.transit_days,
                "cost_cny": w.cost_cny,
                "next_day": w.next_day,
            }
        )

    if rows:
        st.markdown(
            f"#### Planned waves  <span style='color:#9ca3af;font-size:13px;font-weight:400;'> {len(rows)} waves</span>",
            unsafe_allow_html=True,
        )
        html = """
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
        <thead>
        <tr style="border-bottom:1px solid #e5e7eb; color:#9ca3af; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; text-align:left;">
            <th style="padding:12px 10px;">Wave</th>
            <th style="padding:12px 10px;">Destination</th>
            <th style="padding:12px 10px;">Orders</th>
            <th style="padding:12px 10px;">SKUs</th>
            <th style="padding:12px 10px;">Zones</th>
            <th style="padding:12px 10px;">Duration</th>
            <th style="padding:12px 10px;">Workers</th>
            <th style="padding:12px 10px;">Temp</th>
            <th style="padding:12px 10px;">Risk</th>
        </tr>
        </thead>
        <tbody>
        """
        for r in rows:
            html += f"""
            <tr style="border-bottom:1px solid #f3f4f6;">
                <td style="padding:14px 10px; font-weight:600; color:#111827;">{r['wave_id']}</td>
                <td style="padding:14px 10px; color:#374151;">{r['region']}</td>
                <td style="padding:14px 10px; color:#374151;">{r['orders']}</td>
                <td style="padding:14px 10px; color:#374151;">{r['skus']}</td>
                <td style="padding:14px 10px; color:#374151;">{r['zones']}</td>
                <td style="padding:14px 10px; color:#374151;">{r['duration']}</td>
                <td style="padding:14px 10px; color:#374151;">{r['workers']}</td>
                <td style="padding:14px 10px;">{_temp_pill(r['temp'])}</td>
                <td style="padding:14px 10px;">{_risk_pill(r['risk'])}</td>
            </tr>
            """
        html += "</tbody></table>"
        st.html(textwrap.dedent(html))
    else:
        st.info("No waves planned yet.")

    st.markdown("<br>", unsafe_allow_html=True)

    map_cols = st.columns(2)
    with map_cols[0]:
        st.plotly_chart(
            shipment_map(data["shipment"]),
            use_container_width=True,
            key="wave_shipment_map",
        )
    with map_cols[1]:
        st.plotly_chart(
            picking_density_heatmap(data["orders"]),
            use_container_width=True,
            key="wave_heatmap",
        )


# ---------------------------------------------------------------------------
# Page: Inventory
# ---------------------------------------------------------------------------
def inventory_page():
    st.title("Inventory")
    st.caption("Stock health, cold-chain capacity, and exception alerts.")
    st.divider()

    _info_card(
        "How this page works",
        key_signals=[
            "Near-expiry share — Stock with ≤90 days remaining shelf life. Accelerates under flu pressure.",
            "Cold-chain capacity — Frozen and cold storage utilization vs ambient.",
            "General scrap vs flu scrap — Baseline 4.8% grows with scenario intensity.",
        ],
        how_to_use=[
            "Sort by expiry date — Focus on red (<30d) and amber (30-60d) buckets first.",
            "Check cold-chain load — If cold capacity is near limit, delay ambient restocking.",
            "Watch flu scrap acceleration — Values above 20% signal a procurement review.",
        ],
    )

    inv_cols = st.columns(4)
    with inv_cols[0]:
        _kpi_card("Near-expiry items", f"{ik.near_expiry_items}", ik.acceleration_flu_pct)
    with inv_cols[1]:
        cold_share = float((data["orders"]["temp"] != TEMP_ROOM).mean() * 100)
        cold_share_base = float((baseline["orders"]["temp"] != TEMP_ROOM).mean() * 100)
        _kpi_card("Cold-chain share", f"{cold_share:.1f}%", cold_share - cold_share_base)
    with inv_cols[2]:
        _kpi_card("General scrap", f"{ik.general_scrap_pct:.2f}%", 0.0)
    with inv_cols[3]:
        _kpi_card("Flu scrap", f"{ik.flu_scrap_pct:.2f}%", ik.acceleration_flu_pct)

    st.markdown("<br>", unsafe_allow_html=True)

    near_df = near_expiry_table(data["orders"], max_rows=80)
    if near_df.empty:
        st.info("No near-expiry items in the current dataset.")
    else:
        st.markdown("#### Near-Expiry Alert (≤90 days)")
        styled = near_df.style.apply(
            lambda r: [f"background-color: {r['bucket_color']}; color: black" for _ in r],
            axis=1,
        )
        st.dataframe(styled, use_container_width=True, key="inv_near_table")

    st.plotly_chart(
        client_breakdown_chart(demand_split_by_client(st.session_state.scenario_mult)),
        use_container_width=True,
        key="inv_client_breakdown",
    )


# ---------------------------------------------------------------------------
# Page: FEFO & Expiry
# ---------------------------------------------------------------------------
def fefo_expiry_page():
    st.title("FEFO & Expiry")
    st.caption("First-expired-first-out compliance and expiry-risk deep dive.")
    st.divider()

    _info_card(
        "How this page works",
        key_signals=[
            "FEFO compliance — Are near-expiry SKUs being picked before fresher stock?",
            "Expiry acceleration — How much faster is stock decaying under current flu pressure?",
            "Value at risk — Total CNY value of stock that may expire before dispatch.",
        ],
        how_to_use=[
            "Review red buckets daily — <30 days is dispatch-critical.",
            "Adjust picking priority — Move FEFO-sensitive SKUs to morning waves.",
            "Flag for procurement — If >10% of catalog is amber+, trigger a buyer alert.",
        ],
    )

    st.html(textwrap.dedent("""
    <div style="display:flex; gap:12px; margin-bottom:16px;">
        <span class="pill" style="background:#fee2e2;color:#991b1b;"><30 days</span>
        <span class="pill" style="background:#ffedd5;color:#9a3412;">30-60 days</span>
        <span class="pill" style="background:#fef9c3;color:#854d0e;">60-90 days</span>
        <span class="pill" style="background:#d1fae5;color:#065f46;">>90 days</span>
    </div>
    """))

    fefo_cols = st.columns(4)
    with fefo_cols[0]:
        _kpi_card("Near-expiry value", _format_money(ik.near_expiry_value_cny, st.session_state.currency), 0.0)
    with fefo_cols[1]:
        _kpi_card("Flu acceleration", f"{ik.acceleration_flu_pct:.1f}%", ik.acceleration_flu_pct)
    with fefo_cols[2]:
        near_all = near_expiry_table(data["orders"], max_rows=999)
        red_count = len(near_all[near_all["bucket"] == "red"]) if not near_all.empty else 0
        _kpi_card("Critical (<30d)", f"{red_count}", 0.0)
    with fefo_cols[3]:
        _kpi_card("Scrap target", f"{ik.scrap_target_pct:.2f}%", 0.0)

    st.markdown("<br>", unsafe_allow_html=True)

    near_df = near_expiry_table(data["orders"], max_rows=200)
    if not near_df.empty:
        styled = near_df.style.apply(
            lambda r: [f"background-color: {r['bucket_color']}; color: black" for _ in r],
            axis=1,
        )
        st.dataframe(styled, use_container_width=True, key="fefo_table")

    st.plotly_chart(
        cold_cost_heatmap(data["outbreak"]),
        use_container_width=True,
        key="fefo_cold_heatmap",
    )


# ---------------------------------------------------------------------------
# Page: What-If
# ---------------------------------------------------------------------------
def whatif_page():
    st.title("What-If")
    st.caption("Tweak parameters and see how the operation responds.")
    st.divider()

    _info_card(
        "How this page works",
        key_signals=[
            "Flu intensity — Directly scales demand for flu-tier SKUs.",
            "Order count — Total order lines entering the DC today.",
            "Permanent FTE — Core picking staff; harder to change on short notice.",
            "Cold premium — Cost multiplier for refrigerated transport.",
        ],
        how_to_use=[
            "Start from a scenario — Pick Normal, Peak, or Flu Season in the sidebar.",
            "Adjust one variable — See how picking hours, exceptions, and cost shift.",
            "Export the result — Save the parameter set as JSON for reporting.",
        ],
    )

    st.markdown("#### Parameters")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.scenario_mult = st.slider(
            "Flu Intensity Multiplier",
            0.5,
            5.0,
            st.session_state.scenario_mult,
            0.05,
            key="whatif_mult",
        )
        st.session_state.n_orders = st.slider(
            "Order Count", 50, 3000, st.session_state.n_orders, 50, key="whatif_orders"
        )
    with c2:
        st.session_state.fte_permanent = st.slider(
            "Permanent FTE", 0, 40, st.session_state.fte_permanent, 1, key="whatif_fte"
        )
        st.session_state.cold_premium = st.slider(
            "Cold Premium Factor",
            1.0,
            3.0,
            st.session_state.cold_premium,
            0.05,
            key="whatif_cold",
        )

    st.session_state.n_clusters = st.session_state.fte_permanent + st.session_state.fte_temp

    st.markdown("---")
    st.markdown("#### Current KPI Snapshot")

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric("Avg Picking Distance", f"{pk.avg_walking_distance_m:.1f} m")
    with kpi_cols[1]:
        st.metric("Batches", f"{pk.batch_count}")
    with kpi_cols[2]:
        st.metric("Temp Compliance", f"{pk.temperature_compliance_pct:.1f}%")
    with kpi_cols[3]:
        st.metric("Staff Gap", f"{lk.staff_gap_pct:.1f}%")

    kpi_cols2 = st.columns(4)
    with kpi_cols2[0]:
        st.metric("Total Shipment Cost", _format_money(tk.total_shipment_cost_cny, st.session_state.currency))
    with kpi_cols2[1]:
        st.metric("Next-Day Compliance", f"{tk.next_day_compliance_pct:.1f}%")
    with kpi_cols2[2]:
        st.metric("Near-Expiry Items", f"{ik.near_expiry_items}")
    with kpi_cols2[3]:
        st.metric("Forecast Avg/Day", f"{fk.avg_daily_demand:.0f}")

    st.markdown("---")
    st.markdown("#### Export")
    ec1, ec2 = st.columns(2)
    with ec1:
        cfg = {k: st.session_state[k] for k in SCENARIO_PRESETS["Normal"]}
        st.download_button(
            "Save Preset JSON",
            data=json.dumps(cfg, indent=2),
            file_name="pharma_preset.json",
            mime="application/json",
            use_container_width=True,
            key="whatif_export_json",
        )
    with ec2:
        kpi_records = {
            "picking": to_dict(pk),
            "transport": to_dict(tk),
            "inventory": to_dict(ik),
            "labor": to_dict(lk),
            "ml": to_dict(mk),
            "forecast": to_dict(fk),
        }
        kpi_df = pd.DataFrame([{**{"section": s}, **v} for s, v in kpi_records.items()])
        st.download_button(
            "Export KPIs CSV",
            data=kpi_df.to_csv(index=False).encode("utf-8"),
            file_name="pharma_kpis.csv",
            mime="text/csv",
            use_container_width=True,
            key="whatif_export_csv",
        )


# ---------------------------------------------------------------------------
# Page: Documentation
# ---------------------------------------------------------------------------
def documentation_page():
    st.title("Documentation")
    st.caption("Glossary, help, and reference material.")
    st.divider()

    st.markdown("### 📖 Glossary")
    render_glossary()
    st.markdown("---")
    st.markdown("### Contextual Help — All Tooltips")
    render_help_panel()


# ---------------------------------------------------------------------------
# Sidebar + Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Pharma app")
    st.caption("Warehouse Ops")
    st.divider()

    scenario = st.radio(
        "SCENARIO",
        ["Normal", "Peak", "Flu Season"],
        index=["Normal", "Peak", "Flu Season"].index(st.session_state.active_scenario),
        key="sidebar_scenario",
    )
    if scenario != st.session_state.active_scenario:
        st.session_state.active_scenario = scenario
        st.rerun()

    st.divider()
    st.markdown("**OPERATIONS**")

    st.session_state.currency = st.selectbox(
        "Currency",
        ["CNY", "EUR"],
        index=0 if st.session_state.currency == "CNY" else 1,
        key="sidebar_currency",
    )

pages = [
    st.Page(dashboard_page, title="Dashboard", icon="📊"),
    st.Page(wave_planning_page, title="Wave Planning", icon="🌊"),
    st.Page(inventory_page, title="Inventory", icon="📦"),
    st.Page(fefo_expiry_page, title="FEFO & Expiry", icon="⏰"),
    st.Page(whatif_page, title="What-If", icon="🔧"),
    st.Page(documentation_page, title="Documentation", icon="📖"),
]

pg = st.navigation(pages)
pg.run()
