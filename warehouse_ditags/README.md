# D-ITAGS Warehouse Multi-Robot Simulation

A Python implementation of **D-ITAGS: Dynamic Incremental Task Allocation Graph Search** tailored for a warehouse logistics domain with a heterogeneous robot fleet (Drones, Forklifts, and iw.hubs).

This implementation mirrors the architecture, equations, and experiments from the paper:
> *D-ITAGS: A Dynamic Interleaved Approach to Resilient Task Allocation, Scheduling, and Motion Planning*
> (IEEE Robotics and Automation Letters / IROS, Neville et al.)

---

## 1. Quick Start

### Python Environment & Dependencies
Dependencies are already installed in `.venv` in the workspace root:
```bash
# Activate existing virtual environment
source .venv/bin/activate
```

If setting up on a new environment:
```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Running the Simulation

### A. Real-Time Interactive Pygame Visualization
Launches the 2D warehouse viewer with continuous SE2 navigation, drone camera FOV cones, dynamic pallet arrivals, and live HUD metrics (APR, NSQ, TETAQ, Makespan, Repairs):
```bash
.venv/bin/python3 warehouse_ditags/main.py --gui
```

**Interactive Keyboard Controls in GUI:**
- `Space`: Pause / Resume
- `D`: Trigger manual **Task Delay** event
- `H`: Trigger **Increased Traits / Heavy Pallet (150kg)** event
- `F`: Trigger **Agent Failure (Drone battery drop)** event
- `N`: Trigger **New Agent (Spawn iw.hub AMR)** event
- `Esc`: Exit simulation

### B. Benchmark Experiment (Targeted Repair Speedup)
Runs initial D-ITAGS GBFS search on the warehouse domain JSON, injects an `AGENT_FAILURE` event, executes targeted repair, benchmarks repair vs replanning time, and exports a schedule Gantt chart:
```bash
.venv/bin/python3 warehouse_ditags/main.py --experiment
```
*(Gantt chart output saved to `warehouse_ditags/experiments/results/gantt_chart.png`)*

### C. Headless Simulation
Runs fast headless simulation for testing or CI:
```bash
.venv/bin/python3 warehouse_ditags/main.py --headless --steps 100
```

### D. Generate Synthetic Warehouse Problems
Generates custom JSON scenarios with custom fleet sizes:
```bash
.venv/bin/python3 warehouse_ditags/main.py --generate
```

---

## 3. Robot Fleet Traits & Specifications

| Trait Index | Trait Name | Drone | Forklift | iw.hub AMR |
|:---:|:---|:---:|:---:|:---:|
| 0 | `is_aerial` | 1 | 0 | 0 |
| 1 | `max_velocity` | 3.0 m/s | 1.5 m/s | 2.2 m/s |
| 2 | `camera_fidelity` | 20 MP | 0 | 0 |
| 3 | `battery_capacity`| 100 % | 0 | 0 |
| 4 | `lidar_2d_range` | 0 m | 8.0 m | 8.0 m |
| 5 | `lift_capacity` | 0 kg | 500 kg | 1,000 kg |
| 6 | `narrow_aisle_capable` | 0 | 0 | 1 |
| 7 | `drone_nav_signal` | 1 | 0 | 0 |

---

## 4. Architecture & Key Modules

```
warehouse_ditags/
├── config/
│   ├── warehouse_domain.json       # Problem JSON matching repo schema
│   ├── warehouse_map.pgm / .yaml   # Ground occupancy grid (narrow aisles, dividers)
│   └── warehouse_map_aerial.pgm    # Aerial occupancy grid (open airspace)
├── environment/
│   ├── zone.py                     # SE2 zones (Receiving, Staging, Aisles A-D, Delivery, Charging)
│   ├── pallet.py                   # Pallet (R/G/B, 100kg/150kg) & StagingSlot stacks
│   └── warehouse_map.py            # Continuous collision checking and bounds
├── robots/
│   ├── species.py                  # 8-dimensional trait vectors
│   ├── drone_state.py              # Battery drain (3%/min) & charging (30%/min)
│   ├── robot.py                    # SE2 kinematics, motion stepping, state machine
│   └── fleet.py                    # Fleet manager (scalable JSON loading)
├── motion_planning/
│   ├── path_cache.py               # Quantized SE2 memoization cache
│   ├── prm_planner.py              # Probabilistic Roadmap with A* & smoothing
│   └── travel_time.py              # Euclidean lower bound & PRM exact travel times
├── scheduling/
│   ├── schedule.py                 # Task & Schedule dataclasses
│   ├── bounds.py                   # C_LB and C_UB (D-ITAGS Eq. 5)
│   └── milp_scheduler.py           # gurobipy MILP makespan solver (D-ITAGS Eq. 4)
├── task_allocation/
│   ├── allocation_node.py          # Search node (A_N, sigma_N, apr, nsq, tetaq)
│   ├── heuristics.py               # APR (Eq. 1), NSQ (Eq. 2), TETAQ (Eq. 3)
│   ├── allocation_graph.py         # Open, Closed, and Pruned sets
│   └── greedy_best_first.py        # GBFS search loop
├── targeted_repair/
│   ├── event.py                    # 6 event types (Delay, Failure, Degraded, etc.)
│   └── repair_module.py            # Targeted repair logic (Section V & Fig. 2)
├── simulation/
│   ├── pallet_stream.py            # Dynamic stream (random color, rare heavy pallet)
│   ├── event_generator.py          # Monitors conditions and fires repair events
│   └── simulator.py                # Main real-time simulation engine
├── visualization/
│   ├── warehouse_renderer.py       # Pygame 2D interactive UI and live HUD
│   └── stats_plotter.py            # Publication Gantt charts (matplotlib)
├── experiments/
│   ├── problem_generator.py        # Generates synthetic JSON scenarios
│   └── ditags_problem_alt.py       # Experiment benchmark runner
└── main.py                         # Unified CLI entry point
```
