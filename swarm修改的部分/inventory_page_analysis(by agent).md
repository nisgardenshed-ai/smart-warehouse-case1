# Inventory Page Analysis & Improvement Plan

## Executive Summary

After thorough code review of all 10 files and data-model analysis, the **current Inventory page is significantly under-developed compared to what Case 1 requires**. It has only ~50 lines of actual content code showing 4 KPIs, a near-expiry table, and a client breakdown chart. The page fails to deliver on the core Case 1 mandate of **"Dynamic inventory scheduling: Real-time monitoring of bin-level inventory with intelligent replenishment/reallocation recommendations."**

**Verdict: The Inventory page needs substantial expansion -- roughly 3-4x more content -- to meet Case 1 requirements.**

---

## 1. Current Inventory Page Analysis (app.py lines 775-824)

### What Exists Today

| Component | Description | Assessment |
|-----------|-------------|------------|
| **Info Card** | Explains near-expiry share, cold-chain capacity, scrap rates | Acceptable but generic |
| **4 KPI Cards** | Near-expiry items count, Cold-chain share %, General scrap %, Flu scrap % | **Weak** -- scrap rates are lagging indicators, not operational decision-drivers |
| **Near-Expiry Table** | Color-coded table (red/amber/yellow) of items <=90 days | **Good** -- but limited to 80 rows, no actionable recommendations |
| **Client Breakdown Chart** | Bar chart of daily demand by client & flu tier | **Misplaced** -- belongs in Dashboard or Forecast, not Inventory |

### Current Layout
```
[Title + Caption]
[Info Card        -- full width]
[KPI1] [KPI2] [KPI3] [KPI4]
[Near-Expiry Table -- full width]
[Client Breakdown Chart -- full width]
```

### Problems with Current KPI Selection

| Current KPI | Why It's Weak for Inventory | What Should Replace It |
|-------------|---------------------------|----------------------|
| General scrap % | Static baseline (4.8%), never changes in a scenario | **Low-stock SKU count** -- actionable for procurement |
| Flu scrap % | Derived metric, not a real inventory measure | **Cold-chain utilization %** -- capacity planning critical |
| Cold-chain share % | Order mix, not inventory state | **FIFO compliance %** -- directly tied to Case 1 requirements |
| Near-expiry items | Okay but passive | **Replenishment actions pending** -- proactive operations |

---

## 2. Gap Analysis: Case 1 Requirements vs. Current Inventory Page

### Case 1 Task Requirements (from PDF)

> **"Dynamic inventory scheduling: Real-time monitoring of bin-level inventory with intelligent replenishment/reallocation recommendations"**

| Requirement | Status | Severity |
|-------------|--------|----------|
| Bin-level inventory monitoring | **Completely absent** | Critical |
| Intelligent replenishment recommendations | **Completely absent** | Critical |
| Reallocation recommendations | **Completely absent** | Critical |
| Real-time inventory status by temperature zone | **Partial** (only cold-chain share %) | High |
| FIFO strategy optimization tracking | **Completely absent** | High |

### Case 1 Challenge Data Points That Should Drive Inventory Design

| Data Point from Case | Implication for Inventory Page |
|---------------------|-------------------------------|
| 423,600 SKUs, ~38% near-expiry managed | Need **SKU-level inventory browser** with expiry filtering |
| 4 temperature tiers (ambient/cool/cold/frozen) | Need **zone-by-zone capacity dashboard** |
| ~4.8% scrap rate | Need **FIFO compliance tracking** to show reduction |
| "urgently requiring smart dispatch systems to optimize FIFO" | Need **FIFO execution metrics & visual** |
| Peak period 280% volume spike | Need **zone capacity pressure indicators** |

---

## 3. Cross-Page Analysis: What Should Move to Inventory

### From Dashboard Page (dashboard_page)

| Feature in Dashboard | Should It Move to Inventory? | Reasoning |
|---------------------|------------------------------|-----------|
| Sorting progress donut | **No** | Operational metric, belongs in Dashboard |
| Labor load by shift | **No** | Workforce planning, belongs in Dashboard |
| Regional outbreak map | **No** | Epidemiological, belongs in Dashboard |
| **Forecast line chart** | **Maybe reference** | Inventory could show "forecasted depletion" overlay |

### From Wave Planning Page (wave_planning_page)

| Feature in Wave Planning | Should It Move to Inventory? | Reasoning |
|-------------------------|------------------------------|-----------|
| Wave risk table | **No** | Dispatch planning, belongs in Wave Planning |
| Shipment map | **No** | Logistics visualization |
| **Picking density heatmap** | **Yes, adapt it** | Show **inventory density by location** instead of pick density |

### From FEFO & Expiry Page (fefo_expiry_page)

| Feature in FEFO & Expiry | Should It Move to Inventory? | Reasoning |
|-------------------------|------------------------------|-----------|
| Near-expiry value KPI | **Keep in both** | Inventory should show value-at-risk too |
| Critical (<30d) count | **Keep in both** | Inventory ops need this daily |
| Cold cost heatmap | **No** | Cost analysis belongs in FEFO |
| **Color-coded expiry buckets legend** | **Yes, add to Inventory** | Users need the legend context |

### Existing visualization.py Functions NOT Used in Inventory

| Function | How It Could Be Used in Inventory |
|----------|----------------------------------|
| `warehouse_2d()` | **Inventory location map** -- show stock levels by physical location |
| `warehouse_3d()` | Alternative view of above |
| `picking_density_heatmap()` | Adapt to **inventory density heatmap** |

---

## 4. Detailed Improvement Recommendations

### A. NEW Content That Must Be Added

#### 1. Temperature Zone Capacity Dashboard (NEW -- Critical)

**What**: Visual gauges/bars showing utilization of each temperature zone.

**Why Case 1 needs it**: "varying temperature requirements (ambient, cool, cold, frozen), making sorting rules highly complex" -- managers need to see zone capacity pressure.

**Implementation**: Use warehouse layout data (32 ambient bins, 16 cold A, 16 cold B, 16 frozen) vs. actual SKU placement.

```python
# Compute zone utilization
zone_cap = warehouse.groupby(['zone', 'temp']).size()  # bin count per zone
zone_usage = orders.groupby(['zone', 'temp'])['sku_id'].nunique()  # SKUs stored
utilization = zone_usage / zone_cap * 100
```

**Visualization**: Horizontal bar chart or bullet gauges showing % utilization per zone.

---

#### 2. Warehouse Inventory Location Map (NEW -- Critical)

**What**: 2D scatter plot of warehouse locations colored by inventory level (qty) or expiry risk.

**Why Case 1 needs it**: "Real-time monitoring of bin-level inventory" -- this is the literal visualization of bin-level stock.

**Implementation**: The `warehouse_2d()` function already exists. Adapt it to show:
- Location markers sized by total qty at that location
- Color by expiry risk (green=healthy, red=critical)
- Overlay temperature zones

**Data**: Aggregate orders by `location_id` to get per-location inventory.

---

#### 3. FSN (Fast/Slow/Non-Moving) Classification Chart (NEW -- High)

**What**: Categorize SKUs by movement velocity and show value distribution.

**Why Case 1 needs it**: "Some pharmaceutical products have near-expiry scrap rates of ~4.8%, urgently requiring smart dispatch systems to optimize FIFO strategy" -- FSN identifies which SKUs need FIFO attention.

**Implementation**:
```python
# Classify by qty percentile
sku_agg['fsn_class'] = pd.qcut(sku_agg['qty'], 
    q=[0, 0.5, 0.9, 1.0], 
    labels=['Non-moving', 'Slow-moving', 'Fast-moving'])
```

**Visualization**: Treemap or pie chart showing SKU count and value by FSN class.

---

#### 4. Smart Replenishment Recommendations Panel (NEW -- Critical)

**What**: Table of SKUs needing replenishment with recommended actions.

**Why Case 1 needs it**: This is EXPLICITLY required -- "intelligent replenishment/reallocation recommendations."

**Implementation logic**:
```
For each SKU:
  IF shelf_remaining_days < 30 AND qty > 100:
     RECOMMEND: "Expedite dispatch -- high-value near-expiry stock"
  IF qty < safety_stock_threshold:
     RECOMMEND: "Replenish -- stock below safety level"
  IF fsn_class == 'Fast-moving' AND shelf_remaining_days < 90:
     RECOMMEND: "Priority FIFO pick -- fast mover nearing expiry"
  IF temp == COLD/FROZEN AND zone_utilization > 80%:
     RECOMMEND: "Reallocate to alternate cold zone -- capacity constraint"
```

**Visualization**: Action-oriented table with pill badges (Expedite / Replenish / Reallocate / Monitor).

---

#### 5. FIFO Compliance Tracker (NEW -- High)

**What**: Metric and trend showing whether near-expiry stock is being picked before fresher stock.

**Why Case 1 needs it**: "urgently requiring smart dispatch systems to optimize FIFO strategy" -- you can't optimize what you don't measure.

**Implementation**:
```python
# For each SKU with multiple inventory entries, 
# check if oldest batch is being picked first
fifo_compliance = compute_fifo_score(orders)  # % of picks that follow FIFO
```

**Visualization**: KPI card with trend arrow + small gauge chart.

---

#### 6. Low-Stock & Stockout Risk Alerts (NEW -- High)

**What**: Highlight SKUs below safety stock thresholds.

**Why Case 1 needs it**: "Hot-selling products frequently stock out (annual loss ~RMB 420m)" -- inventory page must flag stockout risks.

**Implementation**:
```python
safety_stock = sku_median_daily_demand * lead_time_days * safety_factor
low_stock_skus = sku_agg[sku_agg['qty'] < safety_stock]
```

**Visualization**: Alert cards or table with red/amber badges.

---

#### 7. Near-Expiry Promotion Suggestions (NEW -- High)

**What**: For near-expiry SKUs, suggest discount % and target channel.

**Why Case 1 needs it**: "Generate expiry warnings and **promotion suggestions**" -- current page only has warnings, no suggestions.

**Implementation logic**:
```
IF shelf_remaining_days < 30:
    SUGGEST: "30% discount, target: Primary Care clinics (faster turnover)"
IF shelf_remaining_days 30-60:
    SUGGEST: "15% discount, target: Chain pharmacies"
IF shelf_remaining_days 60-90:
    SUGGEST: "10% discount bundle with fast-moving SKU"
```

---

#### 8. Interactive SKU Inventory Browser (NEW -- Medium)

**What**: Filterable data table showing all SKUs with inventory levels, location, expiry status.

**Why**: With 423,600 SKUs, managers need to filter and search. The current near-expiry table only shows <=90 days.

**Features**:
- Filter by: temperature zone, tier, FSN class, expiry bucket
- Search by SKU name
- Sort by: qty, value, shelf_remaining_days
- Expandable rows showing location details

---

### B. Content That Should Be Removed or Relocated

| Current Content | Action | Destination |
|----------------|--------|-------------|
| Client breakdown chart | **Remove** | Already in Dashboard page |
| General scrap % KPI | **Replace** | Not actionable for ops |
| Flu scrap % KPI | **Replace** | Use zone utilization instead |

---

## 5. Recommended New Layout

```
Row 1: Title + Caption + Scenario badge
Row 2: [Info Card -- full width]

Row 3: 4 KPI Cards (revised)
  [Low-stock alerts]  [Cold-chain utilization]  [Near-expiry items]  [FIFO compliance %]

Row 4: Two columns
  Left (0.5): Temperature Zone Utilization Chart
  Right (0.5): FSN Classification (treemap or donut)

Row 5: Two columns
  Left (0.5): Warehouse Inventory Location Map (2D)
  Right (0.5): Low-Stock Risk Alerts Table

Row 6: [Smart Replenishment Recommendations -- full width]
        Action-oriented table with pill badges

Row 7: [Near-Expiry Alert Table with Promotion Suggestions -- full width]
        Enhanced version of current table + recommendation column

Row 8: [Interactive SKU Inventory Browser with Filters -- full width]
        Filterable, sortable, searchable full inventory view
```

---

## 6. Implementation Priority

| Priority | Feature | Effort | Impact on Case 1 Grade |
|----------|---------|--------|----------------------|
| P0 | Smart replenishment recommendations | Medium | **Critical** -- explicit requirement |
| P0 | Warehouse inventory location map | Low | **Critical** -- "bin-level monitoring" |
| P0 | Zone capacity utilization | Low | **High** -- temperature complexity |
| P1 | FIFO compliance tracker | Medium | **High** -- "optimize FIFO" |
| P1 | FSN classification | Low | **Medium** -- inventory health |
| P1 | Low-stock alerts | Low | **High** -- stockout prevention |
| P2 | Near-expiry promotion suggestions | Low | **Medium** -- explicit requirement |
| P2 | Interactive SKU browser | Medium | **Medium** -- usability |

---

## 7. Data Model Notes for Implementation

The existing data model **already supports** most of these features -- you don't need to change data_generator.py:

| Data Need | Existing Column/Function | Notes |
|-----------|-------------------------|-------|
| Bin-level stock | `orders['location_id']` + `warehouse` | Aggregate orders by location |
| Temperature zone | `orders['zone']`, `orders['temp']` | Ready to use |
| Expiry status | `orders['shelf_remaining_days']`, `orders['near_expiry']` | Ready to use |
| SKU metadata | `orders['sku_id']`, `orders['sku_name']`, `orders['tier']` | Ready to use |
| Physical coordinates | `orders['loc_x']`, `orders['loc_y']` | For 2D map |
| Warehouse capacity | `build_warehouse_layout()` returns zone/temp per bin | For utilization % |
| Value | `orders['case_value']` | For value-at-risk |

### New Helper Functions Needed (in app.py or new module)

```python
def compute_sku_inventory(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders to SKU-level inventory view."""
    
def compute_zone_utilization(orders: pd.DataFrame, warehouse: pd.DataFrame) -> pd.DataFrame:
    """Calculate % utilization per temperature zone."""
    
def compute_fsn_classification(sku_inventory: pd.DataFrame) -> pd.DataFrame:
    """Classify SKUs as Fast/Slow/Non-moving."""
    
def compute_replenishment_recommendations(sku_inventory: pd.DataFrame) -> pd.DataFrame:
    """Generate smart replenishment/reallocation recommendations."""
    
def compute_fifo_compliance(orders: pd.DataFrame) -> float:
    """Calculate FIFO compliance percentage."""
    
def compute_low_stock_alerts(sku_inventory: pd.DataFrame) -> pd.DataFrame:
    """Identify SKUs below safety stock."""
```

---

## 8. Team Collaboration Notes

### Your Scope (Inventory Page Only)
You should modify **only** the `inventory_page()` function in `app.py` (lines 775-824) and add any new helper functions at the module level. Your changes should:

1. **Read from existing data** (`data["orders"]`, `data["warehouse"]`, `data["catalog"]`)
2. **Import from existing modules** (metrics, visualization, data_generator)
3. **Not modify** `data_generator.py`, `clustering.py`, `forecast.py`, `metrics.py`, `visualization.py`

### Suggested New Functions to Add (in app.py, outside inventory_page)

Add these helper functions near the other helpers (around line 220):

```python
def _compute_inventory_by_sku(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order lines to SKU-level inventory snapshot."""
    ...

def _compute_zone_utilization(orders: pd.DataFrame, warehouse: pd.DataFrame) -> pd.DataFrame:
    """Compute temperature zone capacity utilization."""
    ...

def _compute_replenishment_actions(sku_inv: pd.DataFrame) -> pd.DataFrame:
    """Generate smart replenishment/reallocation recommendations."""
    ...
```

### Integration Point

Inside `inventory_page()`, access data via:
```python
def inventory_page():
    orders = data["orders"]        # All order lines
    warehouse = data["warehouse"]  # Location definitions
    catalog = data["catalog"]      # SKU definitions
    ik = inventory_kpis(orders, st.session_state.scenario_mult)  # Existing KPIs
    # Your new code here...
```

---

## Summary Checklist

### Must Have (for Case 1 compliance):
- [ ] Bin-level inventory visualization (warehouse map)
- [ ] Temperature zone capacity utilization
- [ ] Smart replenishment/reallocation recommendations table
- [ ] FIFO compliance metric
- [ ] Near-expiry promotion suggestions

### Should Have (strong operational value):
- [ ] FSN (Fast/Slow/Non-moving) classification
- [ ] Low-stock / stockout risk alerts
- [ ] Interactive SKU browser with filters

### Remove/Replace:
- [ ] Remove client breakdown chart (duplicate of Dashboard)
- [ ] Replace scrap-rate KPIs with actionable operational KPIs
