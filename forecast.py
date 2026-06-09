"""
forecast.py
Regional flu outbreak scoring, seasonal demand curves, 7/30/90-day SKU
forecasts with 95% bootstrap confidence bands, FTE / labor projections,
and preset scenarios for the Pharma Flu Logistics Optimizer.

UI language: English only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from data_generator import (
    CHINA_REGIONS,
    CLIENT_HOSPITAL,
    CLIENT_PHARMACY,
    CLIENT_PRIMARY,
    TIER_MILD_OTC,
    TIER_MODERATE_RX,
    TIER_SEVERE_HOSP,
    TIER_NON_FLU,
    flu_multiplier_for_tier,
    Region,
)


# ---------------------------------------------------------------------------
# 1. Regional outbreak score (0..1) — WHO + CN CDC inspired covariates
# ---------------------------------------------------------------------------
def regional_outbreak_score(region: Region) -> float:
    """Composite outbreak risk combining density, low vax, beds, child share.

    Higher score = more vulnerable region for flu surge.
    """
    # Normalize density to 0..1 (cap at 1500 people/km^2)
    density_norm = min(1.0, region.population_density / 1500.0)
    # Lower vaccination -> higher risk; invert and scale
    vax_risk = max(0.0, 1.0 - region.vaccination_rate) * 1.2
    vax_norm = min(1.0, vax_risk)
    # Hospital capacity: higher beds -> better response -> lower risk
    beds_norm = max(0.0, 1.0 - region.hospital_bed_ratio / 6.0)
    # Child share: more children -> higher risk
    child_norm = min(1.0, region.child_share / 0.25)

    # Weighted blend
    score = 0.30 * density_norm + 0.30 * vax_norm + 0.20 * beds_norm + 0.20 * child_norm
    return float(max(0.0, min(1.0, score)))


def outbreak_dataframe(month: int | None = None) -> pd.DataFrame:
    """Return outbreak scores for all 8 China regions.

    If *month* is provided, the static outbreak score is blended with the
    seasonal multiplier for that month so the map reflects time-of-year
    risk (Jan = red, Jul = yellow).
    """
    if month is None:
        season_mult = 1.0
    else:
        season_mult = float(seasonal_multiplier(_mid_month_doy(month)))  # 1.0..2.0
    rows = [
        {
            "region": r.name,
            "lat": r.lat,
            "lon": r.lon,
            "outbreak_score": regional_outbreak_score(r),
            "seasonal_multiplier": season_mult,
            "effective_outbreak": min(1.0, regional_outbreak_score(r) * season_mult),
            "population_density": r.population_density,
            "vaccination_rate": r.vaccination_rate,
            "hospital_bed_ratio": r.hospital_bed_ratio,
            "child_share": r.child_share,
            "base_demand": r.base_demand,
        }
        for r in CHINA_REGIONS
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Month-based seasonal flu curve
# ---------------------------------------------------------------------------
# China flu peaks Dec-Feb; we model a smooth sinusoid with peak at Jan 15.
SEASONAL_PEAK_DOY = 15  # day-of-year for peak
SEASONAL_AMPLITUDE = 1.0  # additional multiplier on top of 1.0 baseline


def seasonal_multiplier(day_of_year: int) -> float:
    """Return seasonal flu multiplier in [1.0, 2.0] for given day-of-year."""
    # Sinusoid centred on Jan 15; min in mid-July
    phase = (day_of_year - SEASONAL_PEAK_DOY) * 2 * math.pi / 365.0
    raw = (math.cos(phase) + 1.0) / 2.0  # 0..1
    return 1.0 + SEASONAL_AMPLITUDE * raw


def seasonal_for_year(month: int) -> np.ndarray:
    """Return 12-element array of seasonal multipliers for each month."""
    days_per_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    mid_doy = []
    cum = 0
    for d in days_per_month:
        mid_doy.append(cum + d / 2)
        cum += d
    return np.array([seasonal_multiplier(int(round(m))) for m in mid_doy])


# ---------------------------------------------------------------------------
# 3. Forecast horizons with 95% bootstrap CI
# ---------------------------------------------------------------------------
@dataclass
class ForecastResult:
    sku_id: str
    sku_name: str
    tier: str
    base_daily: float
    daily_forecast: np.ndarray  # length = horizon
    ci_low: np.ndarray
    ci_high: np.ndarray


def forecast_sku_demand(
    catalog: pd.DataFrame,
    outbreak: pd.DataFrame,
    scenario_mult: float,
    month: int,
    horizon: int,
    n_resamples: int,
    seed: int,
) -> list[ForecastResult]:
    """Forecast *horizon* days of demand for each SKU with 95% bootstrap CI."""
    rng = np.random.default_rng(seed)
    results: list[ForecastResult] = []

    # Aggregate outbreak-score per region -> weighted demand
    score_col = "effective_outbreak" if "effective_outbreak" in outbreak.columns else "outbreak_score"
    outbreak_index = {row["region"]: float(row[score_col]) for _, row in outbreak.iterrows()}
    base_total = sum(r.base_demand for r in CHINA_REGIONS)
    season = seasonal_multiplier(_mid_month_doy(month))

    # Per-region expected demand
    region_demand = {
        r.name: (r.base_demand / base_total) * (1.0 + 0.6 * outbreak_index[r.name])
        for r in CHINA_REGIONS
    }

    for _, sku in catalog.iterrows():
        tier = sku["tier"]
        # Region-pooled baseline
        regional_sum = sum(region_demand.values())
        # SKU share of tier
        tier_share = _tier_share(catalog, tier)
        # Daily baseline for this SKU
        base_daily = max(1.0, regional_sum * tier_share)
        # Apply scenario + season
        fmul = flu_multiplier_for_tier(tier, scenario_mult) * season
        scale = base_daily * fmul
        # Daily noise (Poisson-like) and small weekly seasonality
        day_index = np.arange(horizon)
        weekly = 1.0 + 0.05 * np.sin(2 * math.pi * day_index / 7.0)
        mean = np.maximum(0.0, scale * weekly)
        # Bootstrap CI
        samples = rng.poisson(lam=np.maximum(1.0, mean)[:, None].repeat(n_resamples, axis=1))
        ci_low = np.percentile(samples, 2.5, axis=1)
        ci_high = np.percentile(samples, 97.5, axis=1)
        # Point forecast = mean of bootstrap
        point = samples.mean(axis=1)
        results.append(ForecastResult(
            sku_id=sku["sku_id"],
            sku_name=sku["name"],
            tier=tier,
            base_daily=float(base_daily),
            daily_forecast=point,
            ci_low=ci_low,
            ci_high=ci_high,
        ))
    return results


def _tier_share(catalog: pd.DataFrame, tier: str) -> float:
    n_tier = (catalog["tier"] == tier).sum()
    return max(0.001, n_tier / len(catalog))


def _mid_month_doy(month: int) -> int:
    days_per_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    m = max(1, min(12, month))
    return sum(days_per_month[: m - 1]) + days_per_month[m - 1] // 2


# ---------------------------------------------------------------------------
# 4. Demand split by client type and flu tier
# ---------------------------------------------------------------------------
def demand_split_by_client(scenario_mult: float) -> pd.DataFrame:
    """Return expected daily demand split by client + flu tier."""
    rows = []
    base = {
        CLIENT_HOSPITAL: 320.0,
        CLIENT_PHARMACY: 480.0,
        CLIENT_PRIMARY: 200.0,
    }
    for client, base_val in base.items():
        for tier in [TIER_NON_FLU, TIER_MILD_OTC, TIER_MODERATE_RX, TIER_SEVERE_HOSP]:
            fmul = flu_multiplier_for_tier(tier, scenario_mult)
            rows.append({
                "client": client,
                "tier": tier,
                "daily_demand": round(base_val * fmul * {
                    CLIENT_HOSPITAL:    {TIER_NON_FLU: 0.25, TIER_MILD_OTC: 0.10, TIER_MODERATE_RX: 0.25, TIER_SEVERE_HOSP: 0.40},
                    CLIENT_PHARMACY:    {TIER_NON_FLU: 0.40, TIER_MILD_OTC: 0.40, TIER_MODERATE_RX: 0.15, TIER_SEVERE_HOSP: 0.05},
                    CLIENT_PRIMARY:     {TIER_NON_FLU: 0.45, TIER_MILD_OTC: 0.40, TIER_MODERATE_RX: 0.10, TIER_SEVERE_HOSP: 0.05},
                }[client][tier], 1),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. FTE / staffing model
# ---------------------------------------------------------------------------
SHIFT_HOURS = 8.0
SHIFTS_PER_DAY = 3
HOURS_PER_FTE_DAY = SHIFT_HOURS * SHIFTS_PER_DAY  # 24h coverage per FTE if single


def fte_calculation(
    total_demand: float,
    fte_permanent: int,
    fte_temp: int,
    picker_throughput_per_hr: float = 35.0,
) -> dict:
    """Compute staffing adequacy, gap, cost, and picking error."""
    capacity_lines_per_fte_day = picker_throughput_per_hr * SHIFT_HOURS
    total_fte = max(0, fte_permanent + fte_temp)
    capacity = total_fte * capacity_lines_per_fte_day
    gap_pct = max(-0.5, (total_demand - capacity) / max(total_demand, 1.0))
    utilization = min(1.5, total_demand / max(capacity, 1.0))
    picking_error = 0.0035 * (1.0 + max(0.0, gap_pct) * 1.5)
    temp_cost_cny = fte_temp * 8 * 220.0  # 8h shift, 220 CNY/shift
    perm_cost_cny = fte_permanent * 8 * 320.0  # 320 CNY/shift permanent
    return {
        "total_fte": total_fte,
        "capacity_lines": capacity,
        "demand_lines": total_demand,
        "staff_gap_pct": gap_pct,
        "utilization": utilization,
        "picking_error_rate": picking_error,
        "temp_daily_cost_cny": temp_cost_cny,
        "permanent_daily_cost_cny": perm_cost_cny,
        "total_daily_labor_cny": temp_cost_cny + perm_cost_cny,
    }


# ---------------------------------------------------------------------------
# 6. Preset scenarios
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict] = {
    "Regular Non-Flu":              {"scenario_mult": 1.0,  "month": 7,  "label": "Baseline, mid-summer."},
    "Standard Peak Flu":            {"scenario_mult": 2.8,  "month": 1,  "label": "+280% volume in January peak."},
    "H1N1 3.5x Epidemic":           {"scenario_mult": 3.5,  "month": 1,  "label": "H1N1-style pandemic surge."},
    "Local Small Regional Outbreak":{"scenario_mult": 1.45, "month": 11, "label": "Single-region moderate outbreak."},
}


# ---------------------------------------------------------------------------
# 7. CSV upload calibration
# ---------------------------------------------------------------------------
def apply_history_calibration(history: pd.DataFrame | None, base_orders: int) -> dict:
    """Calibrate baseline order count and flu multiplier from history."""
    if history is None or history.empty:
        return {"baseline_orders": base_orders, "scenario_mult": 1.0, "history_used": False}
    # Pick first numeric column as count
    nums = history.select_dtypes(include="number").columns
    if len(nums) == 0:
        return {"baseline_orders": base_orders, "scenario_mult": 1.0, "history_used": False}
    col = nums[0]
    avg = float(history[col].mean())
    mult = max(0.2, min(6.0, avg / 500.0))
    return {"baseline_orders": int(max(50, avg)), "scenario_mult": mult, "history_used": True}


# ---------------------------------------------------------------------------
# 8. Forecast summary (used by app.py and visualization.py)
# ---------------------------------------------------------------------------
def forecast_summary_table(forecasts: list[ForecastResult], top_k: int = 20) -> pd.DataFrame:
    """Return top-K SKUs by total forecast demand."""
    rows = []
    for f in forecasts:
        rows.append({
            "sku_id": f.sku_id,
            "sku_name": f.sku_name,
            "tier": f.tier,
            "total_demand": float(f.daily_forecast.sum()),
            "avg_daily": float(f.daily_forecast.mean()),
            "ci_low_total": float(f.ci_low.sum()),
            "ci_high_total": float(f.ci_high.sum()),
        })
    df = pd.DataFrame(rows).sort_values("total_demand", ascending=False).head(top_k)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 9. Auto-Demand helper — convert forecast to a target order count
# ---------------------------------------------------------------------------
def auto_demand_order_count(
    catalog: pd.DataFrame,
    scenario_mult: float,
    month: int,
    outbreak: pd.DataFrame | None = None,
) -> int:
    """Return the expected daily order count implied by the forecast model.

    Used when the "Auto-Demand Override" toggle is on, so the manual order
    slider is replaced with a forecast-driven value.
    """
    if outbreak is None:
        outbreak = outbreak_dataframe()
    outbreak_index = {row["region"]: row["outbreak_score"] for _, row in outbreak.iterrows()}
    base_total = sum(r.base_demand for r in CHINA_REGIONS)
    season = seasonal_multiplier(_mid_month_doy(month))
    region_demand = {
        r.name: (r.base_demand / base_total) * (1.0 + 0.6 * outbreak_index[r.name])
        for r in CHINA_REGIONS
    }
    regional_sum = sum(region_demand.values())
    # Blend tier multipliers, weighted by catalog mix
    tier_weights: dict[str, float] = {}
    for tier in (TIER_NON_FLU, TIER_MILD_OTC, TIER_MODERATE_RX, TIER_SEVERE_HOSP):
        tier_weights[tier] = (catalog["tier"] == tier).sum() / max(1, len(catalog))
    weighted_mult = sum(
        tier_weights[t] * flu_multiplier_for_tier(t, scenario_mult) for t in tier_weights
    )
    return int(max(50, regional_sum * weighted_mult * season * 20.0))
