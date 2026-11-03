# D-ITAGS Warehouse Multi-Robot System: AI Agent Operational Guide & Specification

> **Target Audience**: Autonomous AI coding agents (Antigravity, Claude Code, Devin, Cursor), ROS/Robotics orchestration agents, and human roboticists maintaining or extending the codebase.
> **Repository Context**: Implementation of *D-ITAGS: A Dynamic Interleaved Approach to Resilient Task Allocation, Scheduling, and Motion Planning* (Neville et al., IEEE RA-L / IROS).

---

## 1. System Overview & Architectural Intent

The `warehouse_ditags` package solves the unified **Multi-Robot Task Allocation (MRTA), Scheduling, and Motion Planning** problem in an active logistics warehouse. 

### Core Challenges Addressed:
1. **Heterogeneous Robot Coalition Formation**: Tasks require multi-trait capabilities that single robots cannot satisfy alone (e.g., pallet transport requires ground lifting + aerial surveillance/navigation signal).
2. **Interleaved Scalability**: Decouples combinatorial search from continuous motion planning by interleaving Greedy Best-First Search (GBFS), PRM roadmap path caching, and Gurobi Mixed-Integer Linear Programming (MILP).
3. **Resilience via Targeted Repair**: When dynamic events occur (task delays, robot hardware/battery failures, unexpected payload changes), the system performs localized graph repair rather than computationally prohibitive full replanning from scratch (achieving **>300x faster repair**).

---

## 2. Mathematical Mapping to D-ITAGS Paper

Every heuristic, constraint, and optimization objective in this repository directly implements the mathematical definitions in the D-ITAGS paper:

### 2.1 Allocation Percentage Remaining (APR) — Equation (1)
Measures the unfulfilled trait deficit across all tasks under the current allocation $A_N$:
$$\text{APR}(A_N) = \frac{\sum_{j=1}^{M} \|\max(Y_j^* - A_{N,j} Q, \, \mathbf{0})\|_1}{\sum_{j=1}^{M} \|Y_j^*\|_1}$$
- $Y_j^* \in \mathbb{R}_{\ge 0}^K$: Desired trait vector for task $j$ ($K=8$ traits).
- $A_{N,j} \in \mathbb{N}^{1 \times S}$: Robot assignment count vector for task $j$ across $S$ species.
- $Q \in \mathbb{R}^{S \times K}$: Trait matrix of the robot fleet.
- **Implementation**: `warehouse_ditags/task_allocation/heuristics.py:compute_apr`
- **Termination Invariant**: An allocation is complete if and only if $\text{APR} \le 10^{-6}$.

### 2.2 Normalized Schedule Quality (NSQ) — Equation (2)
Normalizes the makespan $C(\sigma_N)$ of schedule $\sigma_N$ between theoretical bounds:
$$\text{NSQ}(\sigma_N) = \text{clamp}\left(\frac{C(\sigma_N) - C_{\text{LB}}}{C_{\text{UB}} - C_{\text{LB}}}, \, 0, \, 1\right)$$
- **Implementation**: `warehouse_ditags/task_allocation/heuristics.py:compute_nsq`

### 2.3 Total Estimated Task Allocation Quality (TETAQ) — Equation (3)
The scalar priority metric guiding GBFS node expansion in the allocation graph:
$$\text{TETAQ} = \alpha \cdot \text{APR} + (1 - \alpha) \cdot \text{NSQ}$$
- **Default Parameter**: $\alpha = 0.3$ (prioritizes high schedule quality once traits are near satisfaction).
- **Implementation**: `warehouse_ditags/task_allocation/heuristics.py:compute_tetaq`

### 2.4 MILP Makespan Optimization Formulation — Equation (4)
For a partial or complete allocation $A_N$, the scheduler solves:
$$\min_{s_j, C} \quad C$$
Subject to:
1. **Makespan definition**: $C \ge s_j + d_j, \quad \forall j \in \mathcal{T}$
2. **Precedence constraints**: $s_v \ge s_u + d_u, \quad \forall (u, v) \in \mathcal{E}_{\text{prec}}$
3. **Robot start transition**: $s_j \ge \tau_{\text{init}}(r, j), \quad \forall r \in A_N(j)$
4. **Robot sequential mutex & travel times**: For any two tasks $i, j$ sharing robot $r$:
   $$s_j \ge s_i + d_i + \tau_{ij}(r) - M(1 - p_{ij}^r)$$
   $$s_i \ge s_j + d_j + \tau_{ji}(r) - M \cdot p_{ij}^r$$
   where $p_{ij}^r \in \{0, 1\}$ is a sequencing binary variable, and $M \gg 0$ is Big-M.
- **Implementation**: `warehouse_ditags/scheduling/milp_scheduler.py:MILPScheduler`
- **Fallback**: When Gurobi license is inactive or times out, a topological ASAP list scheduler provides guaranteed valid schedules.

### 2.5 Theoretical Makespan Bounds — Equation (5)
$$C_{\text{LB}} = \max_{j \in \mathcal{T}} (d_j), \qquad C_{\text{UB}} = \sum_{j \in \mathcal{T}} d_j + 2 M \left(\frac{z}{w_{\min}}\right)$$
- $z$: Diagonal distance of environment ($78.102$ m for $60 \times 50$ m).
- $w_{\min}$: Speed of slowest robot species ($1.5$ m/s for Forklift).
- **Implementation**: `warehouse_ditags/scheduling/bounds.py:compute_makespan_bounds`

---

## 3. Robot Species & Trait Vector Specification

The system uses an 8-dimensional trait representation ($K=8$):

| Index | Trait Identifier | Physical Dimension | Drone | Forklift | iw.hub AMR | Description / Purpose |
|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **0** | `is_aerial` | Binary $\{0, 1\}$ | **1.0** | 0.0 | 0.0 | Aerial navigation layer (ignores ground obstacles) |
| **1** | `max_velocity` | $\text{m/s}$ | **3.0** | 1.5 | 2.2 | Top kinematic cruising speed |
| **2** | `camera_fidelity` | Megapixels ($\text{MP}$) | **20.0** | 0.0 | 0.0 | Overhead HD camera for surveillance/pallet inspection |
| **3** | `battery_capacity`| Percentage ($\%$) | **100.0** | 0.0 | 0.0 | Drone onboard power (subject to discharge/recharge) |
| **4** | `lidar_2d_range` | Meters ($\text{m}$) | 0.0 | **8.0** | **8.0** | Ground safety laser scanner |
| **5** | `lift_capacity` | Kilograms ($\text{kg}$) | 0.0 | **500.0** | **1,000.0** | Max vertical payload lift |
| **6** | `narrow_aisle_capable` | Binary $\{0, 1\}$ | 0.0 | 0.0 | **1.0** | Can traverse Aisles A-D (compact chassis $<0.8\text{m}$) |
| **7** | `drone_nav_signal` | Binary $\{0, 1\}$ | **1.0** | 0.0 | 0.0 | Broadcasts guidance beacons for ground AMRs |

### Coalition Rules:
- **Forklifts** cannot enter Narrow Aisles A-D ($y \in [12.5, 29.5]$).
- **iw.hubs** have heavy lift (1000kg) and narrow aisle access, but require Drone aerial guidance signal (`drone_nav_signal = 1`) when navigating unstructured areas.
- **Drones** fly overhead at $3.0\text{m/s}$, consume $\sim 3\%$ battery per minute in flight, and must RTB (Return to Base) when battery $\le 20\%$.

---

## 4. Coordinate System & Geometry

- **World Frame**: Right-handed continuous $\text{SE}(2)$ coordinates $(x, y, \theta)$ in meters.
  - Dimensions: $X \in [0.0, 60.0]$, $Y \in [0.0, 50.0]$.
  - Outer walls: $1.0\text{m}$ thick perimeter buffer.
- **Occupancy Grids**: Resolution $0.2\text{m/cell} \implies 300 \times 250$ cells.
  - Value 255 = Free space, Value 0 = Occupied.
  - `ground_grid`: Contains outer walls, 4 columns, and 4 narrow-aisle shelf divider walls.
  - `aerial_grid`: Contains outer walls and 4 structural columns (free over shelf dividers).
- **Warehouse Zones**:
  - `Receiving Dock`: $X \in [2.0, 20.0], Y \in [32.0, 48.0]$
  - `Staging Area`: $X \in [22.0, 58.0], Y \in [32.0, 48.0]$ (Hosts 4 staging slots with max stack height of 5 pallets)
  - `Narrow Aisle A`: $X \in [2.0, 58.0], Y \in [26.0, 29.5]$ (iw.hub + Drone only)
  - `Narrow Aisle B`: $X \in [2.0, 58.0], Y \in [21.5, 25.0]$ (iw.hub + Drone only)
  - `Narrow Aisle C`: $X \in [2.0, 58.0], Y \in [17.0, 20.5]$ (iw.hub + Drone only)
  - `Narrow Aisle D`: $X \in [2.0, 58.0], Y \in [12.5, 16.0]$ (iw.hub + Drone only)
  - `Delivery Area`: $X \in [2.0, 36.0], Y \in [2.0, 10.5]$
  - `Charging Pad Zone`: $X \in [38.0, 58.0], Y \in [2.0, 10.5]$ (Hosts drone landing & wireless charging pads)

---

## 5. Complete Codebase Module Directory & File Registry

```
warehouse_ditags/
├── config/
│   ├── warehouse_domain.json       # JSON benchmark scenario definition (schema compatible with repo)
│   ├── warehouse_map.pgm / .yaml   # ROS-compatible ground 2D occupancy grid
│   └── warehouse_map_aerial.pgm    # ROS-compatible aerial 2D occupancy grid
├── environment/
│   ├── zone.py                     # SE(2) Zone dataclass, ZoneType enum, containment tests
│   ├── pallet.py                   # Pallet (Color R/G/B, 100/150kg) & StagingSlot stacks
│   └── warehouse_map.py            # WarehouseMap class: coordinate conversions & continuous collision checking
├── robots/
│   ├── species.py                  # Species trait definitions, bounding radius, speed, mp_index
│   ├── drone_state.py              # DroneBatteryState: discharge (3%/min), charge (30%/min), RTB logic
│   ├── robot.py                    # Robot class: SE(2) state machine, path tracking, motion stepping
│   └── fleet.py                    # Fleet manager: species dictionary, dynamic robot addition/removal
├── motion_planning/
│   ├── path_cache.py               # Quantized SE(2) memoization cache (0.2m spatial hashing)
│   ├── prm_planner.py              # Multi-layer PRM planner (Aerial, Ground Narrow, Ground Wide) + A* + Smoothing
│   └── travel_time.py              # Exact PRM path duration & Euclidean lower bound functions
├── scheduling/
│   ├── schedule.py                 # Task and Schedule data models
│   ├── bounds.py                   # C_LB and C_UB theoretical bounds (Equation 5)
│   └── milp_scheduler.py           # Gurobi MILP makespan scheduler (Equation 4) + topological fallback
├── task_allocation/
│   ├── allocation_node.py          # AllocationNode search node with priority comparison (__lt__)
│   ├── heuristics.py               # compute_apr (Eq 1), compute_nsq (Eq 2), compute_tetaq (Eq 3)
│   ├── allocation_graph.py         # AllocationGraph maintaining Open, Closed, and Pruned sets
│   └── greedy_best_first.py        # GreedyBestFirstSearch loop with candidate coalition pruning
├── targeted_repair/
│   ├── event.py                    # RepairEvent dataclass & EventType enum (6 event types)
│   └── repair_module.py            # TargetedRepairModule: Section V incremental graph repair logic
├── simulation/
│   ├── pallet_stream.py            # Dynamic Poisson pallet arrival generator at Receiving Dock
│   ├── event_generator.py          # Monitors conditions (battery, delays) and generates RepairEvents
│   └── simulator.py                # Central WarehouseSimulator coordinator: physics, tasks, dispatch
├── visualization/
│   ├── warehouse_renderer.py       # Pygame 2D real-time visualizer with live HUD & keyboard interaction
│   └── stats_plotter.py            # Matplotlib multi-robot schedule Gantt chart exporter
├── experiments/
│   ├── problem_generator.py        # Synthetic problem JSON scenario generator
│   └── ditags_problem_alt.py       # D-ITAGS experiment benchmark runner (evaluates repair speedup)
└── main.py                         # Unified command-line entry point
```

---

## 6. Targeted Repair Protocol (Section V & Figure 2)

When dynamic disruptions occur during warehouse execution, the `TargetedRepairModule` handles them as follows:

| Event Type | Trigger Cause | Targeted Repair Action | Complexity |
|:---|:---|:---|:---:|
| `TASK_DELAY` | Robot delayed by obstacle or slow operation | Updates task duration $d_j \leftarrow d_j + \Delta t$; re-runs MILP scheduler on existing allocation. | $\mathcal{O}(\text{MILP})$ (Instantaneous) |
| `AGENT_FAILURE` | Drone low battery ($\le 20\%$) or motor breakdown | Strips failed robot from all incomplete tasks; creates partial AllocationNode; runs warm-started GBFS. | Incremental GBFS ($\sim 5\text{ms}$) |
| `AGENT_DEGRADED` | Robot sensor dirty or mechanical speed halved | Reduces robot speed in fleet; updates transit travel times; re-schedules. | $\mathcal{O}(\text{MILP})$ |
| `INCREASED_TRAITS`| Heavy pallet arrives (150kg requiring 650kg+ capacity) | Updates task desired traits $Y_j^*$; verifies if current coalition suffices; if deficit exists, expands node via GBFS. | Incremental GBFS |
| `TASK_ABORTED` | Order cancelled | Removes task and associated precedence edges; fast MILP re-schedule. | $\mathcal{O}(\text{MILP})$ |
| `NEW_AGENT` | Newly recharged drone or spawned iw.hub joins fleet | Re-evaluates whether new robot lowers makespan without disrupting active tasks. | Incremental GBFS |

---

## 7. Programmatic API Reference for AI Agents

AI agents interacting with or scripting this framework should use the following patterns:

### 7.1 Running Headless Simulation
```python
from warehouse_ditags.simulation.simulator import WarehouseSimulator

# 1. Instantiate simulator with default fleet and map
sim = WarehouseSimulator(alpha=0.3)

# 2. Inject initial pallets and generate tasks
for _ in range(3):
    pallet = sim.pallet_stream.step(dt=100.0)
    if pallet:
        sim.pallets.append(pallet)
        sim._create_tasks_for_pallet(pallet)

# 3. Solve initial D-ITAGS task allocation & schedule
sim.solve_initial_allocation()

# 4. Advance time steps
dt = 0.5
for step in range(200):
    sim.step(dt)
    if step % 50 == 0:
        print(f"Time: {sim.sim_time:.1f}s | Completed Tasks: {sim.completed_tasks_count}")
```

### 7.2 Programmatic Targeted Repair
```python
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType

# Inject an agent failure event programmatically
event = RepairEvent(
    event_type=EventType.AGENT_FAILURE,
    timestamp=sim.sim_time,
    robot_id="drone_0",
    details={"reason": "low_battery"}
)
sim.current_allocation_node = sim.repair_module.handle_event(
    event, sim.tasks, sim.precedence_constraints, sim.current_allocation_node
)
```

---

## 8. CLI Command Recipes

```bash
# 1. Interactive 2D Pygame visualizer
.venv/bin/python3 warehouse_ditags/main.py --gui

# 2. Benchmark experiment (Initial search vs Targeted Repair speedup + Gantt chart)
.venv/bin/python3 warehouse_ditags/main.py --experiment

# 3. Fast headless simulation (100 steps)
.venv/bin/python3 warehouse_ditags/main.py --headless --steps 100

# 4. Generate synthetic warehouse problem JSON
.venv/bin/python3 warehouse_ditags/main.py --generate
```

---

## 9. Invariants & Rules for AI Agents Editing This Codebase

1. **Gurobi Fallback Safety**: Always preserve the `HAS_GUROBI` check and `_heuristic_fallback_schedule` in `milp_scheduler.py`.
2. **SE(2) Continuous Bounds**: Continuous coordinates must remain in $[1.0, 59.0] \times [1.0, 49.0]$ to account for wall thickness.
3. **Narrow Aisle Kinematics**: Robots with trait `narrow_aisle_capable == 0` (Forklifts) MUST NEVER be placed or routed through $Y \in [12.5, 29.5]$ unless in crossway doorways.
4. **Coordinate Frame Integrity**:
   - `WarehouseMap.world_to_grid(x, y)`: Continuous meters to discrete grid index.
   - `WarehouseMap.grid_to_world(gx, gy)`: Grid cell to continuous world coordinates.
   - `WarehouseRenderer.world_to_screen(x, y)`: Continuous meters to Pygame pixels (flips Y axis).
5. **No Blind Full Replanning on Events**: Dynamic events must pass through `TargetedRepairModule` to maintain D-ITAGS paper fidelity.
