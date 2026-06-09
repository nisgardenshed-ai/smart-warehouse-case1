"""
data_generator.py
Pharmaceutical catalog, regional and order generators for the
Pharma Flu Logistics Optimizer.

UI/data language: English only.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants — clinical tiers, storage tiers, client categories
# ---------------------------------------------------------------------------
TEMP_ROOM = "Room Temp (15-25C)"
TEMP_COLD = "Cold Chain (2-8C)"
TEMP_FROZEN = "Frozen (-20C)"

TIER_NON_FLU = "Non-Flu"
TIER_MILD_OTC = "Mild OTC Flu"
TIER_MODERATE_RX = "Moderate Rx Flu"
TIER_SEVERE_HOSP = "Severe Hospital / Vaccine"

CLIENT_HOSPITAL = "Hospital"
CLIENT_PHARMACY = "Independent Pharmacy"
CLIENT_PRIMARY = "Primary Care"

# Multiplier rules
MULT_NO_FLU = 1.0
MULT_MODERATE = 1.45
MULT_PEAK = 2.8
MULT_H1N1 = 3.5
MULT_MINOR_COLD = 1.15

# Case-study baseline
NEAR_EXPIRY_BASELINE = 0.048  # 4.8% scrap rate
NEAR_EXPIRY_THRESHOLD_DAYS = 90

# Labor surcharges (per-order)
LABOR_BASE_CNY = 8.50
COLD_SURCHARGE_CNY = 6.20
PEDIATRIC_SURCHARGE_CNY = 3.40
FLU_SURCHARGE_CNY = 2.10


# ---------------------------------------------------------------------------
# 8 China regions — with WHO + CN CDC inspired covariates and GPS centroid
# ---------------------------------------------------------------------------
@dataclass
class Region:
    name: str
    lat: float
    lon: float
    population_density: float  # people / km^2
    vaccination_rate: float   # 0..1
    hospital_bed_ratio: float # beds / 1000 people
    child_share: float        # 0..1, under-14 share
    base_demand: float        # baseline orders / day for non-flu tier


CHINA_REGIONS: list[Region] = [
    Region("North China (Beijing-Tianjin-Hebei)", 39.90, 116.40, 1320, 0.34, 5.6, 0.15, 90),
    Region("East China (Shanghai-Jiangsu-Zhejiang)", 31.20, 121.47, 1450, 0.31, 5.2, 0.14, 130),
    Region("South China (Guangdong-Guangxi)", 23.13, 113.26, 700, 0.22, 4.1, 0.18, 120),
    Region("Central China (Hubei-Hunan)", 30.55, 114.30, 360, 0.28, 4.6, 0.17, 85),
    Region("Southwest (Sichuan-Chongqing-Yunnan)", 30.65, 104.07, 195, 0.26, 4.0, 0.16, 70),
    Region("Northwest (Shaanxi-Gansu-Ningxia)", 34.27, 108.95, 130, 0.30, 4.4, 0.18, 45),
    Region("Northeast (Liaoning-Jilin-Heilongjiang)", 41.80, 123.43, 290, 0.33, 5.0, 0.13, 60),
    Region("Far West (Xinjiang-Tibet)", 43.80, 87.62,  15, 0.27, 3.8, 0.20, 25),
]


# ---------------------------------------------------------------------------
# Drug catalog
# ---------------------------------------------------------------------------
def _build_catalog_seed() -> list[dict]:
    """Hand-curated starter catalog; expanded deterministically by catalog size."""
    seeds: list[dict] = [
        # Non-flu chronic
        {"name": "Amlodipine 5mg Tablet",       "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 12.0,  "category": "Western"},
        {"name": "Metformin 500mg Tablet",       "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 8.5,   "category": "Western"},
        {"name": "Atorvastatin 20mg Tablet",     "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 22.0,  "category": "Western"},
        {"name": "Losartan 50mg Tablet",         "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 15.0,  "category": "Western"},
        {"name": "Omeprazole 20mg Capsule",      "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 540, "unit_price": 18.0,  "category": "Western"},
        {"name": "Levothyroxine 50mcg Tablet",   "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 25.0,  "category": "Western"},
        {"name": "Salbutamol 100mcg Inhaler",    "tier": TIER_NON_FLU,        "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 48.0,  "category": "Device"},
        {"name": "Paracetamol 500mg Tablet",     "tier": TIER_NON_FLU,        "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 4.0,   "category": "Western"},
        {"name": "Ibuprofen 200mg Tablet",       "tier": TIER_NON_FLU,        "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 5.5,   "category": "Western"},
        {"name": "Cetirizine 10mg Tablet",       "tier": TIER_NON_FLU,        "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 540, "unit_price": 9.0,   "category": "Western"},
        {"name": "Vitamin D3 1000IU Capsule",    "tier": TIER_NON_FLU,        "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 540, "unit_price": 28.0,  "category": "Western"},
        {"name": "Calcium Carbonate 600mg Tab",  "tier": TIER_NON_FLU,        "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 730, "unit_price": 11.0,  "category": "Western"},

        # Mild OTC flu
        {"name": "Acetaminophen-Caffeine Tab",   "tier": TIER_MILD_OTC,      "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 6.5,   "category": "Western"},
        {"name": "Pseudoephedrine 30mg Tab",     "tier": TIER_MILD_OTC,      "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 7.0,   "category": "Western"},
        {"name": "Dextromethorphan Syrup 100ml", "tier": TIER_MILD_OTC,      "rx": False, "pediatric": True,  "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 18.0,  "category": "Western"},
        {"name": "Guaifenesin 600mg ER Tab",     "tier": TIER_MILD_OTC,      "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 14.0,  "category": "Western"},
        {"name": "Phenylephrine Nasal Spray",    "tier": TIER_MILD_OTC,      "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 22.0,  "category": "Western"},
        {"name": "Children Cold Syrup 60ml",     "tier": TIER_MILD_OTC,      "rx": False, "pediatric": True,  "temp": TEMP_ROOM,   "shelf": 270, "unit_price": 26.0,  "category": "Western"},
        {"name": "Zinc Lozenge 5mg",             "tier": TIER_MILD_OTC,      "rx": False, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 9.5,   "category": "Western"},

        # Moderate Rx flu
        {"name": "Oseltamivir 75mg Capsule",     "tier": TIER_MODERATE_RX,   "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 38.0,  "category": "Western"},
        {"name": "Oseltamivir 30mg Pediatric",   "tier": TIER_MODERATE_RX,   "rx": True,  "pediatric": True,  "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 42.0,  "category": "Western"},
        {"name": "Baloxavir 20mg Tablet",        "tier": TIER_MODERATE_RX,   "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 95.0,  "category": "Western"},
        {"name": "Zanamivir Inhalation 5mg",     "tier": TIER_MODERATE_RX,   "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 110.0, "category": "Device"},
        {"name": "Amantadine 100mg Capsule",     "tier": TIER_MODERATE_RX,   "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 540, "unit_price": 19.0,  "category": "Western"},
        {"name": "Rimantadine 100mg Tablet",     "tier": TIER_MODERATE_RX,   "rx": True,  "pediatric": False, "temp": TEMP_ROOM,   "shelf": 540, "unit_price": 24.0,  "category": "Western"},

        # Severe hospital / vaccine
        {"name": "Quadrivalent Flu Vaccine 0.5ml",     "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_COLD,   "shelf": 365, "unit_price": 148.0, "category": "Device"},
        {"name": "Pediatric Flu Vaccine 0.25ml",       "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": True,  "temp": TEMP_COLD,   "shelf": 365, "unit_price": 138.0, "category": "Device"},
        {"name": "H1N1 Monovalent Vaccine 0.5ml",      "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_COLD,   "shelf": 365, "unit_price": 168.0, "category": "Device"},
        {"name": "mRNA Influenza Vaccine 0.3ml",       "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_FROZEN, "shelf": 270, "unit_price": 580.0, "category": "Device"},
        {"name": "Pneumococcal Conjugate 13v 0.5ml",   "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_COLD,   "shelf": 365, "unit_price": 198.0, "category": "Device"},
        {"name": "IV Peramivir 200mg Vial",            "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_ROOM,   "shelf": 365, "unit_price": 880.0, "category": "Western"},
        {"name": "Cell-Based Flu Vaccine 0.5ml",       "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_COLD,   "shelf": 365, "unit_price": 220.0, "category": "Device"},
        {"name": "Adjuvanted Flu Vaccine 0.5ml",       "tier": TIER_SEVERE_HOSP, "rx": True, "pediatric": False, "temp": TEMP_COLD,   "shelf": 365, "unit_price": 245.0, "category": "Device"},
    ]
    return seeds


def build_catalog(size: int, include_pediatric: bool, seed: int) -> pd.DataFrame:
    """Return a catalog of *size* SKUs as a DataFrame.

    The first 32 rows come from the curated seed; remaining rows are
    generated as variations so the catalog scales deterministically.
    """
    rng = random.Random(seed)
    seeds = _build_catalog_seed()
    rows: list[dict] = list(seeds)
    suffixes = ["", " Plus", " Forte", " XR", " DS", " Junior", " Adult", " Max"]
    flavors = ["Original", "Citrus", "Mint", "Berry", "Vanilla"]
    i = 0
    while len(rows) < size:
        base = seeds[i % len(seeds)].copy()
        suf = suffixes[i % len(suffixes)]
        flv = flavors[i % len(flavors)] if rng.random() < 0.4 else ""
        base["name"] = f"{base['name']}{suf} ({flv})" if flv else f"{base['name']}{suf}"
        base["unit_price"] = round(base["unit_price"] * rng.uniform(0.85, 1.25), 2)
        rows.append(base)
        i += 1
    if not include_pediatric:
        rows = [r for r in rows if not r["pediatric"]]
    catalog = pd.DataFrame(rows[:size])
    catalog.reset_index(drop=True, inplace=True)
    catalog["sku_id"] = [f"SKU{1000 + i:04d}" for i in range(len(catalog))]
    return catalog[["sku_id", "name", "tier", "rx", "pediatric", "temp", "shelf", "unit_price", "category"]]


# ---------------------------------------------------------------------------
# Demand multipliers
# ---------------------------------------------------------------------------
def flu_multiplier_for_tier(tier: str, scenario_mult: float) -> float:
    """Map tier to a base multiplier and apply scenario scalar."""
    if tier == TIER_NON_FLU:
        base = MULT_NO_FLU
    elif tier == TIER_MILD_OTC:
        base = MULT_MINOR_COLD
    elif tier == TIER_MODERATE_RX:
        base = MULT_MODERATE
    elif tier == TIER_SEVERE_HOSP:
        base = MULT_PEAK
    else:
        base = 1.0
    return base * scenario_mult


# ---------------------------------------------------------------------------
# Warehouse layout
# ---------------------------------------------------------------------------
def build_warehouse_layout(num_locations: int, seed: int) -> pd.DataFrame:
    """Generate a 2-tier warehouse grid: room / cold / frozen zones.

    Returns DataFrame with columns: location_id, x, y, zone, temp, aisle.
    """
    rng = np.random.default_rng(seed)
    zones: list[tuple[str, str, int]] = [
        (TEMP_ROOM,   "Ambient", 0),
        (TEMP_ROOM,   "Ambient", 1),
        (TEMP_COLD,   "Cold A",  2),
        (TEMP_COLD,   "Cold B",  3),
        (TEMP_FROZEN, "Frozen", 4),
    ]
    rows: list[dict] = []
    per = max(1, num_locations // len(zones))
    for idx, (temp, zone, aisle) in enumerate(zones):
        for k in range(per):
            if len(rows) >= num_locations:
                break
            x = (idx % 3) * 50 + (k % 8) * 5
            y = (idx // 3) * 30 + (k // 8) * 4
            rows.append({
                "location_id": f"L{len(rows):04d}",
                "x": float(x) + rng.uniform(-0.8, 0.8),
                "y": float(y) + rng.uniform(-0.8, 0.8),
                "zone": zone,
                "temp": temp,
                "aisle": aisle,
            })
    return pd.DataFrame(rows[:num_locations])


# ---------------------------------------------------------------------------
# Order generation
# ---------------------------------------------------------------------------
def _client_mix_weights(catalog: pd.DataFrame, mix: Iterable[float]) -> np.ndarray:
    """Weight each catalog row by client preferences (hospital -> severe, etc.)."""
    mix_arr = np.array(mix, dtype=float)
    if mix_arr.sum() <= 0:
        mix_arr = np.array([0.34, 0.50, 0.16])
    mix_arr = mix_arr / mix_arr.sum()
    return mix_arr


def generate_orders(
    n_orders: int,
    catalog: pd.DataFrame,
    warehouse: pd.DataFrame,
    scenario_mult: float,
    client_mix: Iterable[float],
    seed: int,
) -> pd.DataFrame:
    """Generate *n_orders* realistic B2B pharmaceutical orders."""
    rng = np.random.default_rng(seed)
    mix = _client_mix_weights(catalog, client_mix)
    rows: list[dict] = []

    # Region choice weighted by base_demand
    region_weights = np.array([r.base_demand for r in CHINA_REGIONS], dtype=float)
    region_weights = region_weights / region_weights.sum()
    region_idx = rng.choice(len(CHINA_REGIONS), size=n_orders, p=region_weights)

    for i in range(n_orders):
        # Pick client category first
        client_cat_idx = rng.choice(3, p=mix)
        client = [CLIENT_HOSPITAL, CLIENT_PHARMACY, CLIENT_PRIMARY][client_cat_idx]

        # Pick SKU biased by client
        catalog_probs = _client_skew(catalog, client, scenario_mult)
        sku_idx = int(rng.choice(len(catalog), p=catalog_probs))
        sku = catalog.iloc[sku_idx]

        # Quantity by client and tier
        qty = _client_qty(client, sku["tier"], rng)

        # Pick warehouse location matching SKU temp
        loc_pool = warehouse[warehouse["temp"] == sku["temp"]]
        if loc_pool.empty:
            loc_pool = warehouse  # fallback
        loc = loc_pool.sample(1, random_state=int(rng.integers(0, 2**31 - 1))).iloc[0]
        # Slight per-order offset so route distances are non-trivial even when
        # multiple orders share a warehouse location
        offset_x = float(rng.uniform(-0.4, 0.4))
        offset_y = float(rng.uniform(-0.4, 0.4))

        # Region + GPS
        reg = CHINA_REGIONS[int(region_idx[i])]
        lat = reg.lat + rng.normal(0, 0.4)
        lon = reg.lon + rng.normal(0, 0.4)

        # Labor cost components
        base = LABOR_BASE_CNY
        surcharge = 0.0
        if sku["temp"] == TEMP_COLD:
            surcharge += COLD_SURCHARGE_CNY
        elif sku["temp"] == TEMP_FROZEN:
            surcharge += COLD_SURCHARGE_CNY * 1.6
        if sku["pediatric"]:
            surcharge += PEDIATRIC_SURCHARGE_CNY
        if sku["tier"] in (TIER_MILD_OTC, TIER_MODERATE_RX, TIER_SEVERE_HOSP):
            surcharge += FLU_SURCHARGE_CNY
        labor_cost = (base + surcharge) * max(1, qty / 10)

        # Priority & expiry
        priority = int(rng.integers(1, 6))  # 1 highest
        shelf_remaining = int(max(15, rng.normal(sku["shelf"], 60)))
        near_expiry = shelf_remaining <= NEAR_EXPIRY_THRESHOLD_DAYS

        rows.append({
            "order_id": f"O{100000 + i:06d}",
            "sku_id": sku["sku_id"],
            "sku_name": sku["name"],
            "tier": sku["tier"],
            "rx": bool(sku["rx"]),
            "pediatric": bool(sku["pediatric"]),
            "temp": sku["temp"],
            "category": sku.get("category", "Western"),
            "qty": int(qty),
            "unit_price": float(sku["unit_price"]),
            "case_value": round(float(sku["unit_price"]) * int(qty), 2),
            "client": client,
            "region": reg.name,
            "lat": float(lat),
            "lon": float(lon),
            "location_id": loc["location_id"],
            "loc_x": float(loc["x"]) + offset_x,
            "loc_y": float(loc["y"]) + offset_y,
            "zone": loc["zone"],
            "aisle": int(loc["aisle"]),
            "priority": priority,
            "shelf_remaining_days": shelf_remaining,
            "near_expiry": near_expiry,
            "labor_cost_cny": round(labor_cost, 2),
        })
    df = pd.DataFrame(rows)
    return df


def _client_skew(catalog: pd.DataFrame, client: str, scenario_mult: float) -> np.ndarray:
    """Probability vector over catalog rows for a given client category."""
    probs = np.ones(len(catalog), dtype=float)
    for i, row in catalog.iterrows():
        tier = row["tier"]
        if client == CLIENT_HOSPITAL:
            if tier == TIER_SEVERE_HOSP:
                probs[i] *= 6.0
            elif tier == TIER_MODERATE_RX:
                probs[i] *= 3.5
            elif tier == TIER_MILD_OTC:
                probs[i] *= 1.2
            else:
                probs[i] *= 1.0
        elif client == CLIENT_PHARMACY:
            if tier == TIER_MILD_OTC:
                probs[i] *= 5.0
            elif tier == TIER_MODERATE_RX:
                probs[i] *= 2.0
            elif tier == TIER_NON_FLU:
                probs[i] *= 2.0
            else:
                probs[i] *= 0.3
        else:  # Primary Care
            if tier == TIER_MILD_OTC:
                probs[i] *= 3.5
            elif tier == TIER_NON_FLU:
                probs[i] *= 3.0
            elif tier == TIER_MODERATE_RX:
                probs[i] *= 1.5
            else:
                probs[i] *= 0.2
        # Apply flu scenario on top
        probs[i] *= flu_multiplier_for_tier(tier, scenario_mult)
    probs /= probs.sum()
    return probs


def _client_qty(client: str, tier: str, rng: np.random.Generator) -> int:
    """B2B order size by client + tier."""
    if client == CLIENT_HOSPITAL:
        base = rng.integers(40, 240)
    elif client == CLIENT_PHARMACY:
        base = rng.integers(5, 60)
    else:
        base = rng.integers(8, 90)
    if tier == TIER_SEVERE_HOSP:
        base = int(base * rng.uniform(1.2, 2.0))
    elif tier == TIER_MODERATE_RX:
        base = int(base * rng.uniform(0.9, 1.4))
    return max(1, int(base))


# ---------------------------------------------------------------------------
# Historical CSV calibration
# ---------------------------------------------------------------------------
def calibrate_from_history(historical: pd.DataFrame) -> dict:
    """Read a historical order CSV and return calibration parameters."""
    if historical is None or historical.empty:
        return {"avg_orders": 0, "mult_calib": 1.0}
    col_map = {}
    for c in historical.columns:
        cl = c.lower()
        if "date" in cl:
            col_map["date"] = c
        elif "order" in cl and "count" in cl:
            col_map["orders"] = c
        elif "region" in cl:
            col_map["region"] = c
    if "orders" not in col_map:
        # try the first numeric column
        nums = historical.select_dtypes(include="number").columns
        if len(nums) == 0:
            return {"avg_orders": 0, "mult_calib": 1.0}
        col_map["orders"] = nums[0]
    avg = float(historical[col_map["orders"]].mean())
    # Map relative to a notional baseline of 500 orders/day
    mult = avg / 500.0 if avg > 0 else 1.0
    return {"avg_orders": avg, "mult_calib": mult}
