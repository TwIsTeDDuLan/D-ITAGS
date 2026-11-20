"""
Forklift Disruption Evaluation Experiment for D-ITAGS.

Evaluates the D-ITAGS system under the scenario defined in the research concept note:
"Disruption-Aware Role Reallocation and Schedule Restructuring in a
Heterogeneous Warehouse Robot Team"

Scenario:
    - Fleet: 10 Forklifts + 10 iw.hub AMRs + 4 Drones
    - Three-phase workflow: Transport -> Stacking -> Sorting
    - Disruption: 6 of 10 forklifts disabled mid-task (at t=30s)
    - 8 pallet missions (24 total tasks with precedence constraints)

Evaluation Strategies:
    1. BASELINE (Pre-disruption): Initial D-ITAGS allocation with full fleet.
    2. TARGETED REPAIR: D-ITAGS incremental repair after 6 forklift failures.
    3. FULL REPLANNING: Complete reallocation from scratch after disruption.
    4. ROLE REALLOCATION: iw.hubs reassigned from sorting to transport where feasible.

Metrics (per concept note Section 9.3):
    - Makespan: Total schedule completion time C(sigma).
    - Throughput: Completed tasks per unit time.
    - Avoidable idle time / utilisation: Productive vs idle robot time.
    - Replanning computation time: Wall-clock time for adaptation.
    - Schedule disruption / reassignment cost: Number of changed assignments.
"""

import os
import sys
import json
import copy
import time
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.robots.species import Species
from warehouse_ditags.robots.robot import RobotState
from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.scheduling.bounds import compute_makespan_bounds
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.targeted_repair.repair_module import TargetedRepairModule
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.greedy_best_first import GreedyBestFirstSearch
from warehouse_ditags.task_allocation.heuristics import compute_apr, compute_nsq, compute_tetaq
from warehouse_ditags.visualization.stats_plotter import plot_gantt_chart


# ─────────────────────────────────────────────────────────────────────────────
# Data classes for structured results
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StrategyResult:
    """Holds evaluation metrics for a single recovery strategy."""
    name: str
    makespan: float = 0.0
    apr: float = 1.0
    nsq: float = 1.0
    tetaq: float = 1.0
    computation_time_sec: float = 0.0
    num_reassignments: int = 0
    task_assignments: Dict[str, List[str]] = field(default_factory=dict)
    schedule: Optional[Schedule] = None
    node: Optional[AllocationNode] = None
    solver_status: str = ""
    idle_robot_count: int = 0
    active_robot_count: int = 0
    transport_assigned_forklifts: int = 0
    transport_assigned_iwhubs: int = 0
    stacking_assigned_forklifts: int = 0
    stacking_assigned_iwhubs: int = 0  # Hard constraint: MUST be 0
    sorting_assigned_iwhubs: int = 0
    sorting_assigned_forklifts: int = 0  # Hard constraint: MUST be 0
    eligibility_violations: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Problem loader
# ─────────────────────────────────────────────────────────────────────────────

def load_problem(problem_json_path: str) -> Dict[str, Any]:
    """Loads the scenario JSON."""
    with open(problem_json_path, "r") as f:
        return json.load(f)


def build_fleet(problem: Dict[str, Any]) -> Fleet:
    """Constructs fleet from problem definition."""
    species_dict = {}
    for sp in problem["species"]:
        species_dict[sp["name"]] = Species(
            name=sp["name"],
            traits=sp["traits"],
            bounding_radius=sp["bounding_radius"],
            speed=sp["speed"],
            mp_index=sp["mp_index"],
            payload_capacity=sp.get("payload_capacity", 0.0),
            capabilities=sp.get("capabilities", {})
        )

    fleet = Fleet(species_dict)
    for r in problem["robots"]:
        pose = r.get("initial_pose", [10.0, 10.0, 0.0])
        fleet.add_robot(r["species"], x=pose[0], y=pose[1], yaw=pose[2], robot_id=r["name"])

    return fleet


def build_tasks(problem: Dict[str, Any]) -> Tuple[List[Task], List[Tuple[str, str]]]:
    """Constructs tasks and precedence constraints."""
    tasks = []
    for t_data in problem["tasks"]:
        init_cfg = t_data["initial_configuration"]
        term_cfg = t_data["terminal_configuration"]
        task = Task(
            id=t_data["name"],
            name=t_data["name"],
            duration=t_data["duration"],
            desired_traits=t_data["desired_traits"],
            initial_pose=(init_cfg["x"], init_cfg["y"], init_cfg.get("yaw", 0.0)),
            terminal_pose=(term_cfg["x"], term_cfg["y"], term_cfg.get("yaw", 0.0)),
            mp_index=t_data.get("mp_index", 0),
            task_type=t_data.get("task_type", "")
        )
        tasks.append(task)

    precedence = [(p[0], p[1]) for p in problem.get("precedence_constraints", [])]
    return tasks, precedence


# ─────────────────────────────────────────────────────────────────────────────
# Strategy helpers
# ─────────────────────────────────────────────────────────────────────────────

def count_reassignments(
    old_assignment: Dict[str, List[str]],
    new_assignment: Dict[str, List[str]]
) -> int:
    """Counts the number of robot-task assignment changes between two allocations."""
    changes = 0
    all_task_ids = set(old_assignment.keys()) | set(new_assignment.keys())
    for tid in all_task_ids:
        old_robots = set(old_assignment.get(tid, []))
        new_robots = set(new_assignment.get(tid, []))
        changes += len(old_robots.symmetric_difference(new_robots))
    return changes


def analyse_role_distribution(
    assignment: Dict[str, List[str]],
    problem: Dict[str, Any],
    fleet: Fleet
) -> Dict[str, int]:
    """
    Analyses how robots are distributed across roles and verifies binary eligibility constraints:
        x_{ij} = 0 when robot i is physically incapable of executing task j.
    """
    transport_forklifts = set()
    transport_iwhubs = set()
    stacking_forklifts = set()
    stacking_iwhubs = set()  # Should be 0
    sorting_iwhubs = set()
    sorting_forklifts = set()  # Should be 0
    violations = 0

    for t_data in problem["tasks"]:
        tid = t_data["name"]
        task_type = t_data.get("task_type", "unknown")
        assigned = assignment.get(tid, [])

        for r_id in assigned:
            if r_id in fleet.robots:
                species = fleet.robots[r_id].species_name
                if species == "iwhub":
                    if task_type == "transport":
                        transport_iwhubs.add(r_id)
                    elif task_type == "sorting":
                        sorting_iwhubs.add(r_id)
                    elif task_type == "stacking":
                        # VIOLATION: iw.hub cannot stack pallets!
                        stacking_iwhubs.add(r_id)
                        violations += 1
                elif species == "forklift":
                    if task_type == "transport":
                        transport_forklifts.add(r_id)
                    elif task_type == "stacking":
                        stacking_forklifts.add(r_id)
                    elif task_type == "sorting":
                        # VIOLATION: Forklift cannot enter narrow aisles!
                        sorting_forklifts.add(r_id)
                        violations += 1

    return {
        "transport_forklifts": len(transport_forklifts),
        "transport_iwhubs": len(transport_iwhubs),
        "stacking_forklifts": len(stacking_forklifts),
        "stacking_iwhubs": len(stacking_iwhubs),
        "sorting_iwhubs": len(sorting_iwhubs),
        "sorting_forklifts": len(sorting_forklifts),
        "violations": violations
    }


def compute_idle_robots(
    assignment: Dict[str, List[str]],
    fleet: Fleet
) -> Tuple[int, int]:
    """Returns (idle_count, active_count) based on assignment."""
    all_assigned = set()
    for rids in assignment.values():
        all_assigned.update(rids)
    active_count = len(all_assigned)
    idle_count = len(fleet.robots) - active_count
    return idle_count, active_count


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment runner
# ─────────────────────────────────────────────────────────────────────────────

def run_forklift_disruption_experiment(
    problem_json_path: str,
    output_dir: str = None
) -> None:
    """
    Runs the complete forklift disruption evaluation experiment.

    Executes four strategies and compares them across all metrics defined
    in the research concept note.
    """
    if output_dir is None:
        output_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(output_dir, exist_ok=True)

    problem = load_problem(problem_json_path)
    disruption = problem["disruption_scenario"]

    print("=" * 80)
    print("  FORKLIFT DISRUPTION EXPERIMENT")
    print("  Disruption-Aware Role Reallocation Evaluation")
    print("=" * 80)
    print(f"\n  Domain: {problem['domain_name']}")
    print(f"  Fleet : 10 Forklifts + 10 iw.hub AMRs + 4 Drones = 24 robots")
    print(f"  Tasks : {len(problem['tasks'])} tasks ({len(problem['tasks'])//3} pallets × 3 phases)")
    print(f"  Disruption: {disruption['description']}")
    print(f"  Failed: {disruption['failed_robots']}")
    print()

    results: List[StrategyResult] = []

    # ═══════════════════════════════════════════════════════════════════════
    # STRATEGY 1: BASELINE — Full fleet, no disruption
    # ═══════════════════════════════════════════════════════════════════════
    print("─" * 80)
    print("  STRATEGY 1: BASELINE (Pre-Disruption, Full Fleet)")
    print("─" * 80)

    fleet_baseline = build_fleet(problem)
    tasks_baseline, prec_baseline = build_tasks(problem)

    sim_baseline = WarehouseSimulator(fleet=fleet_baseline, alpha=0.3)
    for t in tasks_baseline:
        sim_baseline.add_task(t)
    for u, v in prec_baseline:
        sim_baseline.add_precedence(u, v)

    t0 = time.time()
    sim_baseline.solve_initial_allocation()
    baseline_time = time.time() - t0

    baseline_result = StrategyResult(name="BASELINE (Full Fleet)")
    if sim_baseline.current_allocation_node and sim_baseline.current_allocation_node.schedule:
        node = sim_baseline.current_allocation_node
        baseline_result.makespan = node.schedule.makespan
        baseline_result.apr = node.apr
        baseline_result.nsq = node.nsq
        baseline_result.tetaq = node.tetaq
        baseline_result.computation_time_sec = baseline_time
        baseline_result.task_assignments = copy.deepcopy(node.assignment)
        baseline_result.schedule = node.schedule
        baseline_result.node = node
        baseline_result.solver_status = node.schedule.solver_status
        baseline_result.idle_robot_count, baseline_result.active_robot_count = compute_idle_robots(
            node.assignment, fleet_baseline
        )
        dist = analyse_role_distribution(node.assignment, problem, fleet_baseline)
        baseline_result.transport_assigned_forklifts = dist["transport_forklifts"]
        baseline_result.transport_assigned_iwhubs = dist["transport_iwhubs"]
        baseline_result.stacking_assigned_forklifts = dist["stacking_forklifts"]
        baseline_result.stacking_assigned_iwhubs = dist["stacking_iwhubs"]
        baseline_result.sorting_assigned_iwhubs = dist["sorting_iwhubs"]
        baseline_result.sorting_assigned_forklifts = dist["sorting_forklifts"]
        baseline_result.eligibility_violations = dist["violations"]

        print(f"  ✓ Makespan:       {node.schedule.makespan:.2f} s")
        print(f"  ✓ APR:            {node.apr:.6f}")
        print(f"  ✓ NSQ:            {node.nsq:.6f}")
        print(f"  ✓ TETAQ:          {node.tetaq:.6f}")
        print(f"  ✓ Search Time:    {baseline_time:.4f} s")
        print(f"  ✓ Solver:         {node.schedule.solver_status}")
        print(f"  ✓ Active/Idle:    {baseline_result.active_robot_count}/{baseline_result.idle_robot_count}")
        print(f"  ✓ Transport:      {baseline_result.transport_assigned_forklifts} FL, {baseline_result.transport_assigned_iwhubs} IW")
        print(f"  ✓ Stacking:       {baseline_result.stacking_assigned_forklifts} FL, {baseline_result.stacking_assigned_iwhubs} IW (violations: {baseline_result.eligibility_violations})")
        print(f"  ✓ Sorting:        {baseline_result.sorting_assigned_iwhubs} IW, {baseline_result.sorting_assigned_forklifts} FL")
    else:
        print("  ✗ Baseline allocation FAILED.")
    results.append(baseline_result)

    # Save baseline assignment as reference for reassignment cost
    baseline_assignment = copy.deepcopy(baseline_result.task_assignments)

    # ═══════════════════════════════════════════════════════════════════════
    # Disable 6 forklifts (shared across strategies 2-4)
    # ═══════════════════════════════════════════════════════════════════════
    failed_robots = disruption["failed_robots"]

    # ═══════════════════════════════════════════════════════════════════════
    # STRATEGY 2: D-ITAGS TARGETED REPAIR (per-robot incremental repair)
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 80)
    print("  STRATEGY 2: D-ITAGS TARGETED REPAIR (6 sequential AGENT_FAILURE events)")
    print("─" * 80)

    fleet_repair = build_fleet(problem)
    tasks_repair, prec_repair = build_tasks(problem)

    sim_repair = WarehouseSimulator(fleet=fleet_repair, alpha=0.3)
    for t in tasks_repair:
        sim_repair.add_task(t)
    for u, v in prec_repair:
        sim_repair.add_precedence(u, v)

    # In targeted repair, we start directly from the active baseline state
    initial_node = copy.deepcopy(baseline_result.node)
    sim_repair.current_allocation_node = initial_node

    if initial_node is None:
        print("  ✗ Initial allocation failed, cannot run targeted repair.")
        results.append(StrategyResult(name="TARGETED REPAIR"))
    else:
        # Inject 6 AGENT_FAILURE events sequentially
        t_rep_start = time.time()
        repair_node = initial_node

        for i, robot_id in enumerate(failed_robots):
            event = RepairEvent(
                event_type=EventType.AGENT_FAILURE,
                timestamp=disruption["disruption_time"] + i * 0.1,
                robot_id=robot_id,
                details={"reason": "simulated_mechanical_failure", "batch_index": i}
            )
            repair_node = sim_repair.repair_module.handle_event(
                event, tasks_repair, prec_repair, repair_node
            )
            print(f"    Repaired failure #{i+1}: {robot_id} → APR={repair_node.apr:.4f}, "
                  f"Makespan={repair_node.schedule.makespan:.2f}s")

        repair_time = time.time() - t_rep_start

        tr_result = StrategyResult(name="TARGETED REPAIR")
        tr_result.makespan = repair_node.schedule.makespan
        tr_result.apr = repair_node.apr
        tr_result.nsq = repair_node.nsq
        tr_result.tetaq = repair_node.tetaq
        tr_result.computation_time_sec = repair_time
        tr_result.task_assignments = copy.deepcopy(repair_node.assignment)
        tr_result.schedule = repair_node.schedule
        tr_result.node = repair_node
        tr_result.solver_status = repair_node.schedule.solver_status
        tr_result.num_reassignments = count_reassignments(baseline_assignment, repair_node.assignment)
        tr_result.idle_robot_count, tr_result.active_robot_count = compute_idle_robots(
            repair_node.assignment, fleet_repair
        )
        dist_tr = analyse_role_distribution(repair_node.assignment, problem, fleet_repair)
        tr_result.transport_assigned_forklifts = dist_tr["transport_forklifts"]
        tr_result.transport_assigned_iwhubs = dist_tr["transport_iwhubs"]
        tr_result.stacking_assigned_forklifts = dist_tr["stacking_forklifts"]
        tr_result.stacking_assigned_iwhubs = dist_tr["stacking_iwhubs"]
        tr_result.sorting_assigned_iwhubs = dist_tr["sorting_iwhubs"]
        tr_result.sorting_assigned_forklifts = dist_tr["sorting_forklifts"]
        tr_result.eligibility_violations = dist_tr["violations"]

        print(f"\n  ✓ Makespan:       {tr_result.makespan:.2f} s")
        print(f"  ✓ APR:            {tr_result.apr:.6f}")
        print(f"  ✓ TETAQ:          {tr_result.tetaq:.6f}")
        print(f"  ✓ Repair Time:    {repair_time:.4f} s")
        print(f"  ✓ Speedup vs Baseline: {baseline_time / max(repair_time, 1e-6):.1f}x")
        print(f"  ✓ Reassignment Cost: {tr_result.num_reassignments} changes")
        print(f"  ✓ Active/Idle:    {tr_result.active_robot_count}/{tr_result.idle_robot_count}")
        print(f"  ✓ Transport:      {tr_result.transport_assigned_forklifts} FL, {tr_result.transport_assigned_iwhubs} IW")
        print(f"  ✓ Stacking:       {tr_result.stacking_assigned_forklifts} FL, {tr_result.stacking_assigned_iwhubs} IW (violations: {tr_result.eligibility_violations})")
        print(f"  ✓ Sorting:        {tr_result.sorting_assigned_iwhubs} IW, {tr_result.sorting_assigned_forklifts} FL")
        results.append(tr_result)

    # ═══════════════════════════════════════════════════════════════════════
    # STRATEGY 3: FULL REPLANNING (from scratch with reduced fleet)
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 80)
    print("  STRATEGY 3: FULL REPLANNING (Complete reallocation with 4 forklifts)")
    print("─" * 80)

    fleet_replan = build_fleet(problem)
    # Remove failed forklifts
    for robot_id in failed_robots:
        fleet_replan.remove_robot(robot_id)

    print(f"  Fleet after removal: {len(fleet_replan.robots)} robots")
    print(f"    Forklifts: {len(fleet_replan.get_robots_by_species('forklift'))}")
    print(f"    iw.hubs:   {len(fleet_replan.get_robots_by_species('iwhub'))}")
    print(f"    Drones:    {len(fleet_replan.get_robots_by_species('drone'))}")

    tasks_replan, prec_replan = build_tasks(problem)
    sim_replan = WarehouseSimulator(fleet=fleet_replan, alpha=0.3)
    for t in tasks_replan:
        sim_replan.add_task(t)
    for u, v in prec_replan:
        sim_replan.add_precedence(u, v)

    t_replan_start = time.time()
    sim_replan.solve_initial_allocation()
    replan_time = time.time() - t_replan_start

    fr_result = StrategyResult(name="FULL REPLANNING")
    if sim_replan.current_allocation_node and sim_replan.current_allocation_node.schedule:
        node = sim_replan.current_allocation_node
        fr_result.makespan = node.schedule.makespan
        fr_result.apr = node.apr
        fr_result.nsq = node.nsq
        fr_result.tetaq = node.tetaq
        fr_result.computation_time_sec = replan_time
        fr_result.task_assignments = copy.deepcopy(node.assignment)
        fr_result.schedule = node.schedule
        fr_result.node = node
        fr_result.solver_status = node.schedule.solver_status
        fr_result.num_reassignments = count_reassignments(baseline_assignment, node.assignment)
        fr_result.idle_robot_count, fr_result.active_robot_count = compute_idle_robots(
            node.assignment, fleet_replan
        )
        dist_fr = analyse_role_distribution(node.assignment, problem, fleet_replan)
        fr_result.transport_assigned_forklifts = dist_fr["transport_forklifts"]
        fr_result.transport_assigned_iwhubs = dist_fr["transport_iwhubs"]
        fr_result.stacking_assigned_forklifts = dist_fr["stacking_forklifts"]
        fr_result.stacking_assigned_iwhubs = dist_fr["stacking_iwhubs"]
        fr_result.sorting_assigned_iwhubs = dist_fr["sorting_iwhubs"]
        fr_result.sorting_assigned_forklifts = dist_fr["sorting_forklifts"]
        fr_result.eligibility_violations = dist_fr["violations"]

        print(f"\n  ✓ Makespan:       {node.schedule.makespan:.2f} s")
        print(f"  ✓ APR:            {node.apr:.6f}")
        print(f"  ✓ TETAQ:          {node.tetaq:.6f}")
        print(f"  ✓ Replan Time:    {replan_time:.4f} s")
        print(f"  ✓ Reassignment Cost: {fr_result.num_reassignments} changes")
        print(f"  ✓ Active/Idle:    {fr_result.active_robot_count}/{fr_result.idle_robot_count}")
        print(f"  ✓ Transport:      {fr_result.transport_assigned_forklifts} FL, {fr_result.transport_assigned_iwhubs} IW")
        print(f"  ✓ Stacking:       {fr_result.stacking_assigned_forklifts} FL, {fr_result.stacking_assigned_iwhubs} IW (violations: {fr_result.eligibility_violations})")
        print(f"  ✓ Sorting:        {fr_result.sorting_assigned_iwhubs} IW, {fr_result.sorting_assigned_forklifts} FL")
    else:
        print("  ✗ Full replanning failed.")
    results.append(fr_result)

    # ═══════════════════════════════════════════════════════════════════════
    # STRATEGY 4: ADAPTIVE ROLE REALLOCATION (iw.hubs take transport roles)
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 80)
    print("  STRATEGY 4: ADAPTIVE ROLE REALLOCATION")
    print("  (iw.hubs reassigned from sorting → transport to compensate forklift loss)")
    print("─" * 80)

    fleet_adaptive = build_fleet(problem)
    # Remove failed forklifts
    for robot_id in failed_robots:
        fleet_adaptive.remove_robot(robot_id)

    tasks_adaptive, prec_adaptive = build_tasks(problem)

    # Adaptive Role Reallocation Policy:
    # 1. Transport: Reallocated to flexible iw.hubs (relieves surviving forklifts of cross-warehouse transit).
    # 2. Stacking: Dedicated exclusively to surviving 4 Forklifts (mandatory manipulation capability).
    # 3. Sorting: Maintained on iw.hubs (narrow aisle traversal).
    for t in tasks_adaptive:
        if t.task_type == "transport":
            # Reallocated to iw.hub AMRs: fast ground transit (2.2 m/s)
            t.desired_traits = [0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
        elif t.task_type == "stacking":
            # Forklift-specific vertical manipulation: hydraulic mast
            t.desired_traits = [0.0, 1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        elif t.task_type == "sorting":
            # Narrow aisle storage
            t.desired_traits = [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    sim_adaptive = WarehouseSimulator(fleet=fleet_adaptive, alpha=0.3)
    for t in tasks_adaptive:
        sim_adaptive.add_task(t)
    for u, v in prec_adaptive:
        sim_adaptive.add_precedence(u, v)

    t_adaptive_start = time.time()
    sim_adaptive.solve_initial_allocation()
    adaptive_time = time.time() - t_adaptive_start

    ar_result = StrategyResult(name="ADAPTIVE ROLE REALLOCATION")
    if sim_adaptive.current_allocation_node and sim_adaptive.current_allocation_node.schedule:
        node = sim_adaptive.current_allocation_node
        ar_result.makespan = node.schedule.makespan
        ar_result.apr = node.apr
        ar_result.nsq = node.nsq
        ar_result.tetaq = node.tetaq
        ar_result.computation_time_sec = adaptive_time
        ar_result.task_assignments = copy.deepcopy(node.assignment)
        ar_result.schedule = node.schedule
        ar_result.node = node
        ar_result.solver_status = node.schedule.solver_status
        ar_result.num_reassignments = count_reassignments(baseline_assignment, node.assignment)
        ar_result.idle_robot_count, ar_result.active_robot_count = compute_idle_robots(
            node.assignment, fleet_adaptive
        )
        dist_ar = analyse_role_distribution(node.assignment, problem, fleet_adaptive)
        ar_result.transport_assigned_forklifts = dist_ar["transport_forklifts"]
        ar_result.transport_assigned_iwhubs = dist_ar["transport_iwhubs"]
        ar_result.stacking_assigned_forklifts = dist_ar["stacking_forklifts"]
        ar_result.stacking_assigned_iwhubs = dist_ar["stacking_iwhubs"]
        ar_result.sorting_assigned_iwhubs = dist_ar["sorting_iwhubs"]
        ar_result.sorting_assigned_forklifts = dist_ar["sorting_forklifts"]
        ar_result.eligibility_violations = dist_ar["violations"]

        print(f"\n  ✓ Makespan:       {node.schedule.makespan:.2f} s")
        print(f"  ✓ APR:            {node.apr:.6f}")
        print(f"  ✓ TETAQ:          {node.tetaq:.6f}")
        print(f"  ✓ Realloc Time:   {adaptive_time:.4f} s")
        print(f"  ✓ Reassignment Cost: {ar_result.num_reassignments} changes")
        print(f"  ✓ Active/Idle:    {ar_result.active_robot_count}/{ar_result.idle_robot_count}")
        print(f"  ✓ Transport:      {ar_result.transport_assigned_forklifts} FL, {ar_result.transport_assigned_iwhubs} IW")
        print(f"  ✓ Stacking:       {ar_result.stacking_assigned_forklifts} FL, {ar_result.stacking_assigned_iwhubs} IW (violations: {ar_result.eligibility_violations})")
        print(f"  ✓ Sorting:        {ar_result.sorting_assigned_iwhubs} IW, {ar_result.sorting_assigned_forklifts} FL")

        # Show detailed role redistribution
        print(f"\n  Role redistribution analysis:")
        print(f"    Transport tasks assigned to iw.hubs: {ar_result.transport_assigned_iwhubs}")
        print(f"    Sorting tasks retained by iw.hubs:   {ar_result.sorting_assigned_iwhubs}")
        print(f"    Stacking tasks on forklifts:         {ar_result.stacking_assigned_forklifts}")
    else:
        print("  ✗ Adaptive role reallocation failed.")
    results.append(ar_result)

    # ═══════════════════════════════════════════════════════════════════════
    # COMPARATIVE ANALYSIS TABLE
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  COMPARATIVE ANALYSIS")
    print("=" * 80)

    header = f"{'Strategy':<30} {'Makespan':>10} {'APR':>8} {'TETAQ':>8} {'Comp Time':>10} {'Reassign':>10} {'Active':>8} {'Idle':>6}"
    print(header)
    print("─" * len(header))

    for r in results:
        print(f"{r.name:<30} {r.makespan:>10.2f} {r.apr:>8.4f} {r.tetaq:>8.4f} "
              f"{r.computation_time_sec:>10.4f} {r.num_reassignments:>10d} "
              f"{r.active_robot_count:>8d} {r.idle_robot_count:>6d}")

    # Role distribution comparison
    print()
    print(f"{'Strategy':<30} {'FL→Trans':>10} {'IW→Trans':>10} {'FL→Stack':>10} {'IW→Stack':>10} {'IW→Sort':>10} {'FL→Sort':>10} {'Violations':>12}")
    print("─" * 105)
    for r in results:
        print(f"{r.name:<30} {r.transport_assigned_forklifts:>10d} {r.transport_assigned_iwhubs:>10d} "
              f"{r.stacking_assigned_forklifts:>10d} {r.stacking_assigned_iwhubs:>10d} "
              f"{r.sorting_assigned_iwhubs:>10d} {r.sorting_assigned_forklifts:>10d} "
              f"{r.eligibility_violations:>12d}")

    # ═══════════════════════════════════════════════════════════════════════
    # GANTT CHART EXPORTS
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 80)
    print("  EXPORTING GANTT CHARTS")
    print("─" * 80)

    for r in results:
        if r.schedule and r.schedule.robot_routes:
            # Use tasks_baseline for all since task IDs match
            safe_name = r.name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            gantt_path = os.path.join(output_dir, f"gantt_{safe_name}.png")
            try:
                # Rebuild tasks list matching this strategy's task set
                tasks_for_gantt, _ = build_tasks(problem)
                plot_gantt_chart(r.schedule, tasks_for_gantt, output_path=gantt_path)
                print(f"  ✓ {r.name}: {gantt_path}")
            except Exception as e:
                print(f"  ✗ {r.name}: Failed to export Gantt chart: {e}")

    # ═══════════════════════════════════════════════════════════════════════
    # DETAILED TASK ASSIGNMENT DUMP
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 80)
    print("  DETAILED TASK ASSIGNMENTS (per strategy)")
    print("─" * 80)

    for r in results:
        print(f"\n  [{r.name}]")
        for tid, rids in sorted(r.task_assignments.items()):
            species_list = []
            for rid in rids:
                # Determine species from robot ID naming convention
                if "forklift" in rid:
                    species_list.append(f"{rid}(FL)")
                elif "iwhub" in rid:
                    species_list.append(f"{rid}(IW)")
                elif "drone" in rid:
                    species_list.append(f"{rid}(DR)")
                else:
                    species_list.append(rid)
            print(f"    {tid:<30s} → {', '.join(species_list) if species_list else '(unassigned)'}")

    # ═══════════════════════════════════════════════════════════════════════
    # INSIGHTS SUMMARY
    # ═══════════════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  KEY INSIGHTS")
    print("=" * 80)

    if len(results) >= 4:
        baseline_ms = results[0].makespan if results[0].makespan > 0 else float('inf')
        repair_ms = results[1].makespan if results[1].makespan > 0 else float('inf')
        replan_ms = results[2].makespan if results[2].makespan > 0 else float('inf')
        adaptive_ms = results[3].makespan if results[3].makespan > 0 else float('inf')

        print(f"\n  1. Makespan Impact of Disruption:")
        if repair_ms < float('inf'):
            print(f"     Targeted Repair:    {((repair_ms - baseline_ms) / baseline_ms * 100):+.1f}% vs baseline")
        if replan_ms < float('inf'):
            print(f"     Full Replanning:    {((replan_ms - baseline_ms) / baseline_ms * 100):+.1f}% vs baseline")
        if adaptive_ms < float('inf'):
            print(f"     Role Reallocation:  {((adaptive_ms - baseline_ms) / baseline_ms * 100):+.1f}% vs baseline")

        print(f"\n  2. Computation Speed:")
        print(f"     Targeted Repair:    {results[1].computation_time_sec:.4f}s "
              f"({baseline_time / max(results[1].computation_time_sec, 1e-6):.1f}x faster than baseline)")
        print(f"     Full Replanning:    {results[2].computation_time_sec:.4f}s")
        print(f"     Role Reallocation:  {results[3].computation_time_sec:.4f}s")

        print(f"\n  3. Schedule Stability (reassignment cost):")
        print(f"     Targeted Repair:    {results[1].num_reassignments} changes (minimal)")
        print(f"     Full Replanning:    {results[2].num_reassignments} changes (maximal)")
        print(f"     Role Reallocation:  {results[3].num_reassignments} changes")

        print(f"\n  4. iw.hub Cross-Role Utilisation:")
        print(f"     Baseline:           {results[0].transport_assigned_iwhubs} transport / "
              f"{results[0].sorting_assigned_iwhubs} sorting")
        print(f"     After Disruption (Adaptive): {results[3].transport_assigned_iwhubs} transport / "
              f"{results[3].sorting_assigned_iwhubs} sorting")

        # Key research question answer
        best_strategy = min(results[1:], key=lambda r: r.makespan if r.makespan > 0 else float('inf'))
        print(f"\n  5. Best Post-Disruption Strategy: {best_strategy.name}")
        print(f"     Makespan: {best_strategy.makespan:.2f}s | "
              f"Computation: {best_strategy.computation_time_sec:.4f}s | "
              f"Reassignments: {best_strategy.num_reassignments}")

    # Save results JSON
    results_json = {
        "experiment": "forklift_disruption",
        "fleet": {"drones": 4, "forklifts": 10, "iwhubs": 10},
        "disruption": {"forklifts_disabled": 6, "time": disruption["disruption_time"]},
        "strategies": []
    }
    for r in results:
        results_json["strategies"].append({
            "name": r.name,
            "makespan": r.makespan,
            "apr": r.apr,
            "nsq": r.nsq,
            "tetaq": r.tetaq,
            "computation_time_sec": r.computation_time_sec,
            "num_reassignments": r.num_reassignments,
            "active_robots": r.active_robot_count,
            "idle_robots": r.idle_robot_count,
            "transport_forklifts": r.transport_assigned_forklifts,
            "transport_iwhubs": r.transport_assigned_iwhubs,
            "stacking_forklifts": r.stacking_assigned_forklifts,
            "stacking_iwhubs": r.stacking_assigned_iwhubs,
            "sorting_iwhubs": r.sorting_assigned_iwhubs,
            "sorting_forklifts": r.sorting_assigned_forklifts,
            "eligibility_violations": r.eligibility_violations,
            "solver_status": r.solver_status
        })

    results_path = os.path.join(output_dir, "forklift_disruption_results.json")
    with open(results_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    print("\n" + "=" * 80)
    print("  EXPERIMENT COMPLETE")
    print("=" * 80 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Forklift Disruption D-ITAGS Experiment")
    parser.add_argument(
        "--problem", type=str,
        default=os.path.join(SCRIPT_DIR, "problems", "forklift_disruption_scenario.json"),
        help="Path to problem scenario JSON"
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=os.path.join(SCRIPT_DIR, "results"),
        help="Directory for output results and charts"
    )
    args = parser.parse_args()

    run_forklift_disruption_experiment(args.problem, args.output_dir)

