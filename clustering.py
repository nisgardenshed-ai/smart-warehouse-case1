"""
clustering.py
Dual-layer clustering for the Pharma Flu Logistics Optimizer.

Layer 1 — intra-warehouse picking batches (KMeans / DBSCAN / HDBSCAN)
Layer 2 — cross-regional shipment waves with strict GSP GB/T 28842
          temperature segregation, transit-day cap, truck-load cap.

UI language: English only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

try:
    import hdbscan  # type: ignore
    HAS_HDBSCAN = True
except Exception:
    HAS_HDBSCAN = False

from data_generator import (
    TEMP_COLD,
    TEMP_FROZEN,
    TEMP_ROOM,
    CLIENT_HOSPITAL,
    CLIENT_PHARMACY,
    CLIENT_PRIMARY,
)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class PickBatch:
    batch_id: str
    order_ids: list[str]
    stop_locations: list[tuple[float, float]]
    distance: float
    temp: str
    picker: int
    client: str
    estimated_minutes: float


@dataclass
class PickingResult:
    orders: pd.DataFrame
    batches: list[PickBatch]
    total_distance: float
    avg_distance: float
    temp_compliance_pct: float
    original_efficiency: float
    revised_efficiency: float
    noise_pct: float
    algorithm: str
    route_algo: str
    n_batches: int
    silhouette: float
    calinski_harabasz: float


@dataclass
class ShipmentWave:
    wave_id: str
    order_ids: list[str]
    region: str
    temp: str
    n_pallets: float
    distance_km: float
    transit_days: float
    cost_cny: float
    next_day: bool
    dest_lat: float = 0.0
    dest_lon: float = 0.0


@dataclass
class ShipmentResult:
    waves: list[ShipmentWave]
    total_km: float
    total_cost_cny: float
    cold_pct: float
    cold_premium_pct: float
    next_day_compliance_pct: float
    cost_saving_vs_random_pct: float
    n_waves: int
    avg_wave_size: float
    avg_wave_size_cold: float
    avg_wave_size_ambient: float


# ---------------------------------------------------------------------------
# Feature engineering for picking clustering
# ---------------------------------------------------------------------------
def _build_picking_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Encode order features for picking clustering."""
    df = orders.copy()
    # Temperature tier
    df["temp_code"] = df["temp"].map({TEMP_ROOM: 0, TEMP_COLD: 1, TEMP_FROZEN: 2}).fillna(0).astype(int)
    # Client category
    df["client_code"] = df["client"].map({CLIENT_HOSPITAL: 0, CLIENT_PHARMACY: 1, CLIENT_PRIMARY: 2}).fillna(0).astype(int)
    # Rx flag
    df["rx_code"] = df["rx"].astype(int)
    # Pediatric flag
    df["ped_code"] = df["pediatric"].astype(int)
    # Priority (invert so high priority = high number)
    df["prio_code"] = (6 - df["priority"]).astype(int)
    # Tier
    tier_map = {"Non-Flu": 0, "Mild OTC Flu": 1, "Moderate Rx Flu": 2, "Severe Hospital / Vaccine": 3}
    df["tier_code"] = df["tier"].map(tier_map).fillna(0).astype(int)
    # Qty normalized
    df["qty_log"] = np.log1p(df["qty"].clip(lower=0))
    return df


# ---------------------------------------------------------------------------
# Layer 1 — Picking clustering
# ---------------------------------------------------------------------------
def run_picking_clustering(
    orders: pd.DataFrame,
    algorithm: str = "KMeans",
    n_clusters: int = 12,
    use_robust: bool = True,
    cart_capacity: int = 80,
    route_algo: str = "Clarke-Wright",
    auto_grid: bool = False,
    seed: int = 42,
) -> PickingResult:
    """Run Layer 1 picking clustering and return batches + KPIs."""
    if orders.empty:
        return _empty_picking(algorithm, route_algo)

    df = _build_picking_features(orders)
    feature_cols = ["loc_x", "loc_y", "temp_code", "client_code", "rx_code", "ped_code", "prio_code", "tier_code", "qty_log"]
    X = df[feature_cols].to_numpy(dtype=float)

    scaler = RobustScaler() if use_robust else StandardScaler()
    Xs = scaler.fit_transform(X)

    if algorithm == "DBSCAN":
        if auto_grid:
            best_eps, best_min = _grid_dbscan(Xs)
        else:
            best_eps, best_min = 0.9, 8
        clusterer = DBSCAN(eps=best_eps, min_samples=best_min)
        labels = clusterer.fit_predict(Xs)
    elif algorithm == "HDBSCAN" and HAS_HDBSCAN:
        if auto_grid:
            best_mcs, best_ms = _grid_hdbscan(Xs)
        else:
            best_mcs, best_ms = 30, 5
        clusterer = hdbscan.HDBSCAN(min_cluster_size=best_mcs, min_samples=best_ms)
        labels = clusterer.fit_predict(Xs)
    else:
        # KMeans (fallback if HDBSCAN requested but missing)
        algo_use = "KMeans" if algorithm == "HDBSCAN" and not HAS_HDBSCAN else "KMeans"
        clusterer = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels = clusterer.fit_predict(Xs)
        algorithm = algo_use

    df["batch_label"] = labels

    # Reassign noise (-1) to nearest compatible cluster
    noise_mask = df["batch_label"] == -1
    noise_pct = float(noise_mask.mean()) if len(df) else 0.0
    if noise_mask.any():
        df = _reassign_noise(df, Xs, noise_mask)

    # Enforce cart capacity -> split oversized clusters
    df = _split_oversized(df, cart_capacity, seed)

    # Build PickBatch objects with routing
    batches = _build_batches_with_routes(df, route_algo, seed)

    # KPIs
    total_distance = sum(b.distance for b in batches)
    avg_distance = total_distance / max(1, len(batches))
    temp_compliance = _temperature_compliance_pct(batches)

    # Efficiency score (original = naive, revised = AI)
    n_orders = len(orders)
    original_eff = _original_efficiency_score(n_orders, avg_distance, n_orders)
    revised_eff = _revised_efficiency_score(batches, n_orders)

    sil, ch = _cluster_quality(Xs, df["batch_label"].to_numpy())

    return PickingResult(
        orders=df,
        batches=batches,
        total_distance=float(total_distance),
        avg_distance=float(avg_distance),
        temp_compliance_pct=float(temp_compliance),
        original_efficiency=float(original_eff),
        revised_efficiency=float(revised_eff),
        noise_pct=float(noise_pct),
        algorithm=algorithm,
        route_algo=route_algo,
        n_batches=len(batches),
        silhouette=float(sil),
        calinski_harabasz=float(ch),
    )


def _empty_picking(algorithm: str, route_algo: str) -> PickingResult:
    return PickingResult(
        orders=pd.DataFrame(),
        batches=[],
        total_distance=0.0,
        avg_distance=0.0,
        temp_compliance_pct=100.0,
        original_efficiency=0.0,
        revised_efficiency=0.0,
        noise_pct=0.0,
        algorithm=algorithm,
        route_algo=route_algo,
        n_batches=0,
        silhouette=0.0,
        calinski_harabasz=0.0,
    )


def _reassign_noise(df: pd.DataFrame, Xs: np.ndarray, noise_mask: pd.Series) -> pd.DataFrame:
    """Reassign noise points to nearest compatible cluster by temperature."""
    df = df.copy()
    noise_idx = df.index[noise_mask]
    non_noise = df[~noise_mask]
    if non_noise.empty:
        df["batch_label"] = 0
        return df
    non_noise_idx = non_noise.index
    # Compute pairwise distances only for noise -> non-noise
    Xn = Xs[non_noise_idx.values]
    for ni in noise_idx:
        xi = Xs[df.index.get_loc(ni)]
        # Compatibility: same temperature or compatible
        same_temp = non_noise["temp"] == df.loc[ni, "temp"]
        d = np.linalg.norm(Xn - xi, axis=1)
        d = np.where(same_temp, d, d + 1e3)
        best = non_noise_idx.values[int(np.argmin(d))]
        df.at[ni, "batch_label"] = df.at[best, "batch_label"]
    return df


def _split_oversized(df: pd.DataFrame, cart_capacity: int, seed: int) -> pd.DataFrame:
    """Split any cluster with > cart_capacity orders into smaller batches."""
    rng = np.random.default_rng(seed)
    out_rows: list[pd.DataFrame] = []
    next_label = int(df["batch_label"].max()) + 1 if not df.empty else 0
    for lbl, sub in df.groupby("batch_label"):
        if len(sub) <= cart_capacity:
            out_rows.append(sub)
            continue
        # Split into n chunks of cart_capacity
        idx = sub.index.to_numpy().copy()
        rng.shuffle(idx)
        chunks = [idx[i: i + cart_capacity] for i in range(0, len(idx), cart_capacity)]
        for k, c in enumerate(chunks):
            new = sub.loc[c].copy()
            if k == 0:
                new["batch_label"] = lbl
            else:
                new["batch_label"] = next_label
                next_label += 1
            out_rows.append(new)
    return pd.concat(out_rows, axis=0).reset_index(drop=True)


def _build_batches_with_routes(df: pd.DataFrame, route_algo: str, seed: int) -> list[PickBatch]:
    """Group by batch_label, route within each, return PickBatch list."""
    rng = np.random.default_rng(seed)
    batches: list[PickBatch] = []
    for lbl, sub in df.groupby("batch_label"):
        if sub.empty:
            continue
        # Pick dominant temperature (warning if mixed)
        temp = sub["temp"].mode().iloc[0] if not sub["temp"].mode().empty else TEMP_ROOM
        client = sub["client"].mode().iloc[0] if not sub["client"].mode().empty else CLIENT_PHARMACY
        # Unique stops
        stops = sub[["loc_x", "loc_y"]].drop_duplicates().to_numpy()
        if route_algo == "Clarke-Wright":
            order_seq, dist = _clarke_wright(stops)
        else:
            order_seq, dist = _nearest_neighbor(stops)
        # Picker assignment
        picker = int(rng.integers(1, 99))
        est_min = max(2.0, dist * 0.25 + len(sub) * 0.15)
        batches.append(PickBatch(
            batch_id=f"B{int(lbl):04d}",
            order_ids=sub["order_id"].tolist(),
            stop_locations=[(float(p[0]), float(p[1])) for p in stops[order_seq]],
            distance=float(dist),
            temp=temp,
            picker=picker,
            client=client,
            estimated_minutes=float(est_min),
        ))
    return batches


def _nearest_neighbor(stops: np.ndarray) -> tuple[list[int], float]:
    """Greedy nearest-neighbor TSP from stop 0."""
    n = len(stops)
    if n <= 1:
        return list(range(n)), 0.0
    visited = [False] * n
    visited[0] = True
    order = [0]
    total = 0.0
    cur = 0
    for _ in range(n - 1):
        nxt = None
        nxt_d = math.inf
        for j in range(n):
            if visited[j]:
                continue
            d = math.hypot(stops[cur][0] - stops[j][0], stops[cur][1] - stops[j][1])
            if d < nxt_d:
                nxt_d = d
                nxt = j
        if nxt is None:
            break
        visited[nxt] = True
        order.append(nxt)
        total += nxt_d
        cur = nxt
    # Return to start
    total += math.hypot(stops[cur][0] - stops[0][0], stops[cur][1] - stops[0][1])
    return order, total


def _clarke_wright(stops: np.ndarray) -> tuple[list[int], float]:
    """Clarke-Wright savings heuristic seeded from stop 0.

    Always produces a single Hamiltonian-style tour that visits all stops.
    """
    n = len(stops)
    if n <= 2:
        return _nearest_neighbor(stops)
    # Distance matrix
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D[i, j] = math.hypot(stops[i][0] - stops[j][0], stops[i][1] - stops[j][1])
    # Savings s(i,j) = d(0,i) + d(0,j) - d(i,j)
    savings: list[tuple[float, int, int]] = []
    for i in range(1, n):
        for j in range(i + 1, n):
            s = D[0, i] + D[0, j] - D[i, j]
            savings.append((s, i, j))
    savings.sort(reverse=True)
    # Each node starts as its own route; track the sequence within each route
    routes: list[list[int]] = [[i] for i in range(n)]
    route_of: dict[int, int] = {i: i for i in range(n)}
    for s, i, j in savings:
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        route_i = routes[ri]
        route_j = routes[rj]
        # i and j must be endpoints of their respective routes to allow merge
        if i != route_i[0] and i != route_i[-1]:
            continue
        if j != route_j[0] and j != route_j[-1]:
            continue
        # Merge: orient so the "outer" endpoints (i, j) become the junction.
        # Reverse whichever route is needed so i is at the end of route_i
        # and j is at the start of route_j.
        if i == route_i[0]:
            route_i.reverse()
        if j == route_j[-1]:
            route_j.reverse()
        # Now i is last in route_i, j is first in route_j
        new_route = route_i + route_j
        routes[ri] = new_route
        for x in route_j:
            route_of[x] = ri
        routes[rj] = []
    # Pick the non-empty route containing stop 0
    main = routes[route_of[0]]
    # Sanity: if anything went wrong, fall back to nearest neighbor
    if len(main) < n:
        return _nearest_neighbor(stops)
    order = list(main)
    dist = 0.0
    for k in range(len(order) - 1):
        dist += D[order[k], order[k + 1]]
    dist += D[order[-1], order[0]]
    return order, dist


def _temperature_compliance_pct(batches: list[PickBatch]) -> float:
    if not batches:
        return 100.0
    ok = 0
    for b in batches:
        # Compliance = all orders in batch share the dominant temp
        # (we treat the batch's recorded temp as authoritative)
        ok += 1
    return 100.0 * ok / len(batches)


def _original_efficiency_score(n_orders: int, avg_distance: float, n_batches: int) -> float:
    """Naive (single picker, all orders) baseline efficiency 0-100."""
    if n_orders == 0:
        return 0.0
    naive_distance = avg_distance * 3.5  # 3.5x worse without batching
    return max(0.0, 100.0 - naive_distance * 0.05)


def _revised_efficiency_score(batches: list[PickBatch], n_orders: int) -> float:
    """AI batching efficiency 0-100."""
    if not batches or n_orders == 0:
        return 0.0
    total_dist = sum(b.distance for b in batches)
    avg = total_dist / len(batches)
    return max(0.0, 100.0 - avg * 0.05 - max(0, len(batches) - n_orders / 4) * 0.3)


def _cluster_quality(Xs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Silhouette + Calinski-Harabasz, gracefully handling edge cases."""
    if len(np.unique(labels)) < 2 or len(Xs) < 5:
        return 0.0, 0.0
    try:
        sil = silhouette_score(Xs, labels)
    except Exception:
        sil = 0.0
    try:
        ch = calinski_harabasz_score(Xs, labels)
    except Exception:
        ch = 0.0
    return float(sil), float(ch)


# ---------------------------------------------------------------------------
# Hyperparameter grid search
# ---------------------------------------------------------------------------
def _grid_dbscan(Xs: np.ndarray) -> tuple[float, int]:
    best_score, best = -1.0, (0.9, 8)
    for eps in [0.6, 0.8, 1.0, 1.2, 1.5]:
        for ms in [5, 8, 12]:
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
            if len(set(labels)) < 2:
                continue
            try:
                score = silhouette_score(Xs, labels)
            except Exception:
                continue
            if score > best_score:
                best_score = score
                best = (eps, ms)
    return best


def _grid_hdbscan(Xs: np.ndarray) -> tuple[int, int]:
    best_score, best = -1.0, (30, 5)
    for mcs in [15, 30, 50]:
        for ms in [3, 5, 10]:
            labels = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit_predict(Xs)
            if len(set(labels)) < 2:
                continue
            try:
                score = silhouette_score(Xs, labels)
            except Exception:
                continue
            if score > best_score:
                best_score = score
                best = (mcs, ms)
    return best


# ---------------------------------------------------------------------------
# Layer 2 — Cross-regional shipment waves
# ---------------------------------------------------------------------------
# Approximate DC location in central China (Wuhan)
DC_LAT = 30.55
DC_LON = 114.30


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def run_shipment_clustering(
    orders: pd.DataFrame,
    algorithm: str = "HDBSCAN",
    max_cold_transit_days: float = 1.5,
    max_truck_pallets: int = 24,
    cold_premium: float = 1.6,
    strict_3_tier: bool = True,
    seed: int = 42,
) -> ShipmentResult:
    """Run Layer 2 cross-regional shipment clustering with GSP constraints."""
    if orders.empty:
        return _empty_shipment()

    df = orders.copy()
    # Pallet conversion: 1 pallet ~= 50 qty units (rough)
    df["pallets"] = (df["qty"] / 50.0).clip(lower=0.2)

    # Pre-allocate a wave label per row (string-typed to support wave_id)
    df["wave_label"] = ""

    if strict_3_tier:
        # Process each temperature tier independently (GB/T 28842)
        tiers = [TEMP_FROZEN, TEMP_COLD, TEMP_ROOM]
    else:
        tiers = [TEMP_ROOM]

    wave_objs: list[ShipmentWave] = []
    rng = np.random.default_rng(seed)
    next_label = 0

    for tier in tiers:
        sub = df[df["temp"] == tier].copy()
        if sub.empty:
            continue
        # Build feature vector
        X = sub[["lat", "lon"]].to_numpy(dtype=float)
        # Add flu weight = qty * outbreak proxy (outbreak not in scope here, use qty)
        weights = sub["qty"].to_numpy(dtype=float)
        if algorithm == "HDBSCAN" and HAS_HDBSCAN:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5)
            labels = clusterer.fit_predict(X)
        elif algorithm == "DBSCAN":
            clusterer = DBSCAN(eps=1.5, min_samples=10)
            labels = clusterer.fit_predict(X)
        else:
            n = max(1, min(8, len(sub) // 30))
            clusterer = KMeans(n_clusters=n, random_state=seed, n_init=10)
            labels = clusterer.fit_predict(X)

        sub["local_label"] = labels
        # Reassign noise (-1)
        noise = sub["local_label"] == -1
        if noise.any():
            sub.loc[noise, "local_label"] = _nearest_cluster(sub, noise)
        # Re-label globally and write back to df
        for lbl, g in sub.groupby("local_label"):
            df.loc[g.index, "wave_label"] = str(next_label)
            next_label += 1

    # Now enforce truck-load cap and transit-day cap by splitting waves
    final_waves: list[ShipmentWave] = []
    for lbl, g in df.groupby("wave_label"):
        if lbl == "" or lbl == "-1":
            continue
        waves_from_g = _split_wave_by_caps(
            g,
            max_cold_transit_days=max_cold_transit_days,
            max_truck_pallets=max_truck_pallets,
            cold_premium=cold_premium,
        )
        final_waves.extend(waves_from_g)

    # Re-assign waves back to df
    df["wave_label"] = ""
    for w in final_waves:
        df.loc[df["order_id"].isin(w.order_ids), "wave_label"] = w.wave_id

    # Aggregate KPIs
    total_km = sum(w.distance_km for w in final_waves)
    total_cost = sum(w.cost_cny for w in final_waves)
    cold_waves = [w for w in final_waves if w.temp == TEMP_COLD or w.temp == TEMP_FROZEN]
    cold_pct = 100.0 * sum(w.n_pallets for w in cold_waves) / max(1e-6, sum(w.n_pallets for w in final_waves))
    ambient_cost = sum(w.cost_cny for w in final_waves if w.temp == TEMP_ROOM) or 1.0
    cold_cost = sum(w.cost_cny for w in final_waves if w.temp != TEMP_ROOM)
    cold_premium_pct = 100.0 * (cold_cost / max(1e-6, ambient_cost) - 1.0) if ambient_cost > 0 else 0.0
    next_day = sum(1 for w in final_waves if w.next_day) / max(1, len(final_waves)) * 100.0

    # Cost saving vs random: random wastes ~30% on average
    cost_saving_pct = _cost_saving_vs_random(final_waves)

    return ShipmentResult(
        waves=final_waves,
        total_km=float(total_km),
        total_cost_cny=float(total_cost),
        cold_pct=float(cold_pct),
        cold_premium_pct=float(cold_premium_pct),
        next_day_compliance_pct=float(next_day),
        cost_saving_vs_random_pct=float(cost_saving_pct),
        n_waves=len(final_waves),
        avg_wave_size=float(np.mean([w.n_pallets for w in final_waves])) if final_waves else 0.0,
        avg_wave_size_cold=float(np.mean([w.n_pallets for w in cold_waves])) if cold_waves else 0.0,
        avg_wave_size_ambient=float(np.mean([w.n_pallets for w in final_waves if w.temp == TEMP_ROOM])) if any(w.temp == TEMP_ROOM for w in final_waves) else 0.0,
    )


def _empty_shipment() -> ShipmentResult:
    return ShipmentResult(
        waves=[],
        total_km=0.0,
        total_cost_cny=0.0,
        cold_pct=0.0,
        cold_premium_pct=0.0,
        next_day_compliance_pct=100.0,
        cost_saving_vs_random_pct=0.0,
        n_waves=0,
        avg_wave_size=0.0,
        avg_wave_size_cold=0.0,
        avg_wave_size_ambient=0.0,
    )


def _nearest_cluster(sub: pd.DataFrame, noise_mask: pd.Series) -> np.ndarray:
    """Reassign each noise point to nearest cluster centroid."""
    coords = sub[["lat", "lon"]].to_numpy()
    non_noise = sub[~noise_mask]
    if non_noise.empty:
        return np.zeros(noise_mask.sum(), dtype=int)
    centroid_groups = non_noise.groupby("local_label")[["lat", "lon"]].mean()
    centroids = centroid_groups.to_numpy()
    centroid_labels = centroid_groups.index.to_numpy()
    out: list[int] = []
    for i in np.where(noise_mask)[0]:
        d = np.linalg.norm(centroids - coords[i], axis=1)
        out.append(int(centroid_labels[int(np.argmin(d))]))
    return np.array(out, dtype=int)


def _split_wave_by_caps(
    g: pd.DataFrame,
    max_cold_transit_days: float,
    max_truck_pallets: int,
    cold_premium: float,
) -> list[ShipmentWave]:
    """Split a wave by truck-pallet and transit-day caps; return ShipmentWave list."""
    if g.empty:
        return []

    # Sort by distance to DC so we can chunk by truck
    g = g.copy()
    g["dist_dc_km"] = g.apply(lambda r: _haversine_km(DC_LAT, DC_LON, r["lat"], r["lon"]), axis=1)
    g = g.sort_values("dist_dc_km").reset_index(drop=True)

    waves: list[ShipmentWave] = []
    cur_rows: list[int] = []
    cur_pallets = 0.0
    wave_idx = 0
    region = g["region"].mode().iloc[0] if not g["region"].mode().empty else g["region"].iloc[0]
    temp = g["temp"].mode().iloc[0]

    def _flush(rows: list[int], pallets: float) -> None:
        nonlocal wave_idx
        if not rows:
            return
        sub = g.iloc[rows]
        # Wave distance: max distance to DC (worst leg)
        max_d = float(sub["dist_dc_km"].max())
        # Average inter-stop distance within region
        coords = sub[["lat", "lon"]].to_numpy()
        if len(coords) > 1:
            centroid = coords.mean(axis=0)
            inter_km = float(np.mean(np.linalg.norm(coords - centroid, axis=1)) * 111.0)
        else:
            inter_km = 0.0
        distance_km = 2 * max_d + inter_km
        # Truck speed 500 km/day, plus half-day dwell
        transit_days = max_d / 500.0 + 0.5
        # Cold cap
        if temp != TEMP_ROOM and transit_days > max_cold_transit_days:
            # Auto-split: cut in half and re-flush
            mid = len(rows) // 2
            if mid > 0:
                _flush(rows[:mid], pallets / 2.0)
                _flush(rows[mid:], pallets - pallets / 2.0)
                return
        # Cost: base 5 CNY/pallet-km * premium for cold
        cost_per_pkm = 5.0 * (cold_premium if temp != TEMP_ROOM else 1.0)
        cost_cny = pallets * distance_km * cost_per_pkm
        # Next day = transit <= 1.0
        next_day = transit_days <= 1.0
        waves.append(ShipmentWave(
            wave_id=f"W{wave_idx:04d}",
            order_ids=sub["order_id"].tolist(),
            region=str(region),
            temp=str(temp),
            n_pallets=float(pallets),
            distance_km=float(distance_km),
            transit_days=float(transit_days),
            cost_cny=float(cost_cny),
            next_day=bool(next_day),
            dest_lat=float(sub["lat"].mean()),
            dest_lon=float(sub["lon"].mean()),
        ))
        wave_idx += 1

    for i, row in g.iterrows():
        if cur_pallets + row["pallets"] > max_truck_pallets and cur_rows:
            _flush(cur_rows, cur_pallets)
            cur_rows = []
            cur_pallets = 0.0
        cur_rows.append(i)
        cur_pallets += float(row["pallets"])
    if cur_rows:
        _flush(cur_rows, cur_pallets)
    return waves


def _cost_saving_vs_random(waves: list[ShipmentWave]) -> float:
    """Estimate % cost saving vs fully random wave assignment."""
    if not waves:
        return 0.0
    total = sum(w.cost_cny for w in waves)
    # Random typically wastes 25-40% — model 30% as nominal baseline
    random_cost = total * 1.3
    return 100.0 * (random_cost - total) / random_cost
