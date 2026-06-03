# Smart Warehouse Sorting & Dispatch System — System Architecture Document

## Case 1: Enterprise AI Development Challenge
**Course**: Digital Innovation | SDC MSc Innovation Management  
**Date**: June 2026

---

## 1. Executive Summary

This document describes the system architecture of the **Smart Warehouse Sorting & Dispatch System (SWAVE)**, a prototype web application designed for a large pharmaceutical logistics enterprise managing 128 distribution centers, 423,600 SKUs, and 90,000+ daily orders.

**Live Demo**: https://mj26xasfyfjyy.ok.kimi.link

---

## 2. Business Context

### 2.1 Enterprise Profile
| Metric | Value |
|--------|-------|
| Logistics Centers | 128 (incl. 6 central warehouses) |
| Distribution Stations | 856 |
| Warehouse Area | 2.65M sqm (GSP-standard) |
| Annual Throughput | >90M cases |
| Product Lines (SKU) | 423,600 |
| Partner Manufacturers | 8,600 |
| Daily Active Customers | >36,000 |
| Next-Day Delivery Rate | >88% |

### 2.2 Core Challenges Addressed
1. **SKU Complexity**: 38% near-expiry items, multiple temperature zones (ambient, cool, cold, frozen)
2. **Order Fragmentation**: Average 3-5 items/order, >90,000 daily orders
3. **Time Pressure**: Same-day sorting for >88% next-day delivery promise
4. **Labor Bottleneck**: 0.35% error rate, RMB 9M+ annual return losses
5. **Inventory Turnover**: 4.8% near-expiry scrap rate

---

## 3. System Architecture

### 3.1 Architecture Overview
```
┌─────────────────────────────────────────────────────────────┐
│                    Presentation Layer                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐  │
│  │ Dashboard│ │Wave Alloc│ │Inventory │ │ Expiry Alerts│  │
│  │    (/)   │ │  (/waves)│ │(/inventory)│ │   (/expiry)  │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐               │
│  │Simulation│ │ Settings │ │    Login     │               │
│  │(/sim)    │ │(/settings)│ │   (/login)   │               │
│  └──────────┘ └──────────┘ └──────────────┘               │
├─────────────────────────────────────────────────────────────┤
│                   Component Layer                            │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐  │
│  │  Navbar  │ │  Header  │ │ DataCard │ │  StatusBadge │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐               │
│  │ FilterBar│ │  Layout  │ │   Footer     │               │
│  └──────────┘ └──────────┘ └──────────────┘               │
├─────────────────────────────────────────────────────────────┤
│                   Data/Mock Layer                            │
│  • Realistic pharmaceutical SKU data                         │
│  • Simulated warehouse operational metrics                   │
│  • Temperature zone classification                           │
│  • Expiry date calculations                                  │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 Technology Stack
| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| Framework | React | 19 | UI library |
| Language | TypeScript | 5.x | Type safety |
| Build Tool | Vite | 7.2.4 | Fast development & bundling |
| Styling | Tailwind CSS | 3.4.19 | Utility-first CSS |
| UI Components | shadcn/ui | latest | Pre-built accessible components |
| Charts | Recharts | latest | Data visualization |
| Charts | Apache ECharts | latest | Advanced charts |
| Animation | Framer Motion | latest | UI animations & transitions |
| Icons | Lucide React | latest | Icon system |
| Numbers | react-countup | latest | Animated KPI counters |
| Dates | date-fns | latest | Date formatting |
| Notifications | react-hot-toast / sonner | latest | Toast notifications |

### 3.3 Design System
- **Color Palette**: Dark navy base (#1a2332), cyan operations (#22d3ee), teal cold-chain (#14b8a6), red alerts (#ef4444)
- **Typography**: Noto Sans SC (CJK) + JetBrains Mono (data)
- **Layout**: 80px sidebar + 64px header + responsive content area
- **Dark Mode**: Default (operational floor optimized), light mode toggle in settings

---

## 4. Core Features Implementation

### 4.1 Smart Wave Allocation (`/waves`)
| Feature | Implementation | Business Value |
|---------|---------------|----------------|
| Wave Summary Cards | 3 DataCards with count-up animations | At-a-glance wave status |
| Wave List Table | Sortable 7-column table with pagination | Detailed wave tracking |
| Risk Analysis | Semi-circular gauge chart (0-100 scale) | Proactive risk identification |
| What-If Panel | 4 parameter controls + 3 result metrics | Scenario planning |

### 4.2 Dynamic Inventory Scheduling (`/inventory`)
| Feature | Implementation | Business Value |
|---------|---------------|----------------|
| Flow KPI Cards | Inbound/Outbound/Net Flow with sparklines | Real-time inventory visibility |
| Zone Utilization | 3 cards with ring charts (Ambient/Cool/Cold) | Temperature zone monitoring |
| Inbound Table | Sortable 8-column transactions table | Track all inbound movements |
| SKU Stock Levels | Scatter plot by category | Identify stock imbalances |
| Replenishment Gantt | Horizontal timeline for restocking tasks | Visual replenishment planning |
| Supplier Performance | Horizontal bar chart with quality scores | Supplier relationship management |

### 4.3 Near-Expiry Alert (`/expiry`)
| Feature | Implementation | Business Value |
|---------|---------------|----------------|
| Alert Summary | 3 KPI cards (Total/Critical/Scrap Cost) | Priority triage |
| Expiry Product Table | 9-column table with color-coded days-left | Actionable expiry tracking |
| Discount by Window | Bar chart with recommended discount % | Automated pricing suggestions |
| Risk Scatter Plot | Bubble chart (margin vs risk vs stock qty) | Strategic decision support |
| Replenishment Suggestions | Priority-ranked action table | Streamlined replenishment workflow |

### 4.4 Visual Dashboard (`/`)
| Feature | Implementation | Business Value |
|---------|---------------|----------------|
| Wave Progress | Stacked bar chart (W31-W41) | Overall wave completion status |
| Alert Classification | 2x2 grid (error/system/cold-chain/delay) | Multi-dimensional alert view |
| Team Load | Donut chart with center label | Workload distribution |
| Warehouse Map | SVG floor plan with 4 zones | Spatial warehouse overview |
| Cold-Chain Monitoring | 3 zone cards with ring charts + sparklines | Temperature compliance |
| On-Time Rate | Large KPI (94.7%) with trend | Service level tracking |

### 4.5 What-If Simulation (`/simulation`)
| Feature | Implementation | Business Value |
|---------|---------------|----------------|
| 6 Parameter Controls | Sliders/toggles for order volume, staffing, SKU complexity, zone mix, time limit, wave size | Flexible scenario configuration |
| Processing Time Projection | Line chart (estimated vs actual) | Capacity planning |
| Error Rate Projection | Line chart with confidence bands | Quality risk assessment |
| Throughput Area Chart | Stacked area (orders/hour capacity) | Bottleneck identification |
| Staff Utilization | Stacked bar (regular vs temp staff) | Workforce optimization |
| Wave-by-Wave Impact | Detailed metrics table | Granular impact analysis |
| Scenario Comparison | Baseline vs simulated delta cards | Decision justification |

---

## 5. Business Scenario Demo

### 5.1 Flu Season Peak Simulation
**Scenario**: A regional warehouse during flu season with order volume surging 280%.

**Simulation Parameters**:
- Order Volume Multiplier: 2.8x
- Staffing Level: 100% (baseline)
- SKU Complexity: High (medication variety)
- Time Limit: 8 hours (same-day dispatch)

**System Response**:
1. Wave allocation engine automatically redistributes orders into optimized waves
2. Risk gauge shifts from green (23) to yellow-orange (67)
3. Processing time projection extends by 3.2x
4. Staff utilization peaks at 94%, triggering temp staff recommendation
5. Error rate projection increases from 0.35% to 0.78%
6. System recommends: add 2.5x temporary staff, split large waves, prioritize cold-chain items

**Business Impact**:
- Without system: potential breach of 88% next-day delivery SLA
- With system: proactive resource allocation maintains 91% on-time rate

---

## 6. Page Structure & Navigation

```
SWAVE System
├── /login          — Enterprise authentication (video background)
├── /               — Main Dashboard (central overview)
├── /waves          — Smart Wave Allocation
├── /simulation     — What-If Scenario Simulation
├── /inventory      — Dynamic Inventory Scheduling
├── /expiry         — Near-Expiry Alert Management
└── /settings       — System Settings (profile/notifications/display/privacy)
```

---

## 7. Data Model

### 7.1 Core Entities
```typescript
interface Wave {
  id: string;
  status: 'loading' | 'completed' | 'alert' | 'warning';
  orderCount: number;
  skuTypes: number;
  startTime: Date;
  progress: number; // 0-100
  zone: 'ambient' | 'cool' | 'cold' | 'frozen';
}

interface SKU {
  id: string;
  name: string;
  category: 'western' | 'tcm' | 'device';
  batch: string;
  expiryDate: Date;
  stockQty: number;
  zone: TemperatureZone;
  supplier: string;
}

interface InventoryTransaction {
  batchId: string;
  skuName: string;
  category: string;
  quantity: number;
  zone: TemperatureZone;
  supplier: string;
  eta: Date;
  status: 'pending' | 'received' | 'processing' | 'completed';
}

type TemperatureZone = 'ambient' | 'cool' | 'cold' | 'frozen';
type AlertStatus = 'normal' | 'completed' | 'loading' | 'alert' | 'warning' | 'cold-chain' | 'warning-teal';
```

---

## 8. Deployment Information

| Item | Details |
|------|---------|
| **Deployment URL** | https://mj26xasfyfjyy.ok.kimi.link |
| **Build Output** | `/mnt/agents/output/app/dist/` |
| **Tech Stack** | React 19 + TypeScript + Vite + Tailwind CSS |
| **Type Check** | Passed (0 errors) |
| **Build Status** | Successful |

---

## 9. Development Approach

This prototype was developed using a **multi-agent parallel development workflow**:

1. **Design Phase**: Professional designer created complete design system (design tokens, color palette, typography, 6 page designs)
2. **Scaffold Phase**: Core infrastructure — Dashboard (landing page), shared components, routing, theming
3. **Parallel Development**: 3 agent teams working simultaneously:
   - Team 1: Wave Allocation + Simulation
   - Team 2: Inventory Management + Expiry Alerts
   - Team 3: Login + Settings
4. **Integration**: Octopus merge of all branches, TypeScript error fixes, build verification

**Development Time**: ~15 minutes end-to-end

---

## 10. Future Enhancements

| Priority | Enhancement | Technical Approach |
|----------|------------|-------------------|
| P1 | Backend API integration | RESTful API with Node.js/Express |
| P1 | Real-time data (WebSocket) | Socket.io for live dashboard updates |
| P2 | Authentication system | JWT-based auth with role-based access |
| P2 | Database persistence | PostgreSQL + Redis caching |
| P3 | AI-powered wave optimization | Machine learning model for wave allocation |
| P3 | Mobile companion app | React Native with shared components |

---

*Document generated: June 3, 2026*  
*System: SWAVE v1.0.0*  
*Powered by Kimi AI*
