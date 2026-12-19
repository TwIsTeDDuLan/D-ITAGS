# D-ITAGS Warehouse Multi-Robot Simulation

A Python implementation of **D-ITAGS: Dynamic Incremental Task Allocation Graph Search** tailored for an active warehouse logistics domain with a heterogeneous robot fleet (**Aerial Drones**, **Forklifts**, and **iw.hub AMRs**), extended with **Bottleneck-Aware Adaptive Role Reallocation**.

This implementation mirrors the architecture, mathematical equations, and targeted repair experiments from:
> *D-ITAGS: A Dynamic Interleaved Approach to Resilient Task Allocation, Scheduling, and Motion Planning*  
> (IEEE Robotics and Automation Letters / IROS, Neville et al.)

---

## 1. Quick Start

### Python Environment & Dependencies
Dependencies (NumPy, Matplotlib, Pillow, Pygame, Gurobi) are configured in `.venv` in the workspace root:
```bash
source .venv/bin/activate
```

---

## 2. Running the Simulation & Visual Suite

### A. Real-Time Interactive Pygame 2D Visualizer
Launches the `1400x920` isotropic 1:1 metric warehouse viewer with yaw-oriented SE(2) robot kinematics, multi-bay storage racks, vertical pallet stacking pads, drone FOV cones, wireless coalition guidance beams, and a live side telemetry & bottleneck inspector:
```bash
.venv/bin/python3 warehouse_ditags/main.py --gui
```

**Interactive Keyboard Controls in GUI:**
- `Space`: Pause / Resume simulation
- `+` / `-`: Increase / decrease simulation playback speed (`0.25x` to `8.0x`)
- `K`: Trigger **Forklift Mechanical Failure** & execute **Bottleneck-Aware Adaptive Role Reallocation**
- `F`: Trigger **Drone Low-Battery RTB** (`AGENT_FAILURE` + autonomous wireless pad charging)
- `D`: Inject **Task Delay** (+10s aisle congestion)
- `H`: Spawn **Urgent Heavy Pallet (150kg)** inbound mission
- `N`: Spawn **New Agent** (new `iw.hub` AMR joins fleet)
- `G`: Toggle **PRM Multi-Layer Roadmap Graph** overlay
- `S`: Save high-resolution PNG snapshot to `warehouse_ditags/experiments/results/`
- `Esc`: Exit simulation

### B. Coalition Benchmark Experiment (Targeted Repair Speedup + Spatial Map)
Runs initial D-ITAGS GBFS search on the 3-phase coalition domain, injects a mid-mission `AGENT_FAILURE`, benchmarks targeted repair speedup, and exports both the publication Gantt chart and 2D spatial PRM trajectory map:
```bash
.venv/bin/python3 warehouse_ditags/main.py --experiment
```

### C. Forklift Disruption & Adaptive Role Reallocation Benchmarks
Evaluates 24-robot and 28-robot multi-wave forklift breakdown scenarios across **Baseline**, **D-ITAGS Targeted Repair**, **Full Replanning**, and **Bottleneck-Aware Adaptive Role Reallocation**, exporting Gantt charts, 4-panel strategy comparison dashboards, and spatial route maps:
```bash
.venv/bin/python3 warehouse_ditags/main.py --disruption-benchmark
```

### D. Offscreen Animated Simulation Replay & Storyboard
Renders a headless offscreen continuous SE(2) simulation session through multi-wave arrivals, forklift failures, adaptive `iw.hub` role shifting, and drone wireless charging, saving `warehouse_simulation_demo.gif` and `warehouse_simulation_storyboard.png`:
```bash
.venv/bin/python3 warehouse_ditags/main.py --record-demo
```

### E. Fast Headless Continuous Simulation
```bash
.venv/bin/python3 warehouse_ditags/main.py --headless --steps 150
```

---

## 3. Heterogeneous Fleet Capability & Trait Matrix

| Trait Index | Trait Identifier | Drone | Forklift | iw.hub AMR | Operational Role |
|:---:|:---|:---:|:---:|:---:|:---|
| 0 | `is_aerial` | 1.0 | 0.0 | 0.0 | Aerial navigation layer (clears ground racks) |
| 1 | `max_velocity` | 3.0 m/s | 1.5 m/s | 2.2 m/s | Nominal kinematic cruising velocity |
| 2 | `camera_fidelity` | 20.0 MP | 0.0 | 0.0 | Overhead HD pallet stacking inspection |
| 3 | `battery_capacity` | 100.0 % | 0.0 | 0.0 | Onboard battery (RTB wireless charge <= 20%) |
| 4 | `heavy_transport` | 0.0 | 1.0 | 1.0 | Cross-warehouse pallet transport (>= 100 kg) |
| 5 | `vertical_pallet_stacking` | 0.0 | 1.0 | 0.0 | Forklift-exclusive hydraulic vertical stacking |
| 6 | `narrow_aisle_capable` | 0.0 | 0.0 | 1.0 | Compact chassis (< 0.8 m) for Narrow Aisles A–D |
| 7 | `drone_nav_signal` | 1.0 | 0.0 | 0.0 | Aerial guidance beacon broadcast |

---

## 4. Module Directory

```
warehouse_ditags/
├── config/                         # Domain JSON & ROS PGM/YAML occupancy grids
├── environment/                    # Continuous SE(2) WarehouseMap, Zones, Pallets & StagingSlots
├── robots/                         # Species capability traits, Robot kinematics, DroneBatteryState, Fleet
├── motion_planning/                # Zero-copy multi-layer PRMPlanner, PathCache & travel time queries
├── scheduling/                     # Task/Schedule models, Eq. (5) bounds & causal Gurobi MILPScheduler
├── task_allocation/                # AllocationNode, Eq. (1)-(3) heuristics, x_ij=0 eligibility & GBFS
├── targeted_repair/                # D-ITAGS Section V TargetedRepairModule & closed-form role reallocation
├── simulation/                     # Atomic coalition WarehouseSimulator, PalletArrivalStream & EventGenerator
├── visualization/                  # Pygame WarehouseRenderer, Matplotlib stats_plotter & simulation_recorder
├── experiments/                    # Coalition & multi-wave forklift disruption benchmark runners
└── main.py                         # Unified CLI entry point
```
