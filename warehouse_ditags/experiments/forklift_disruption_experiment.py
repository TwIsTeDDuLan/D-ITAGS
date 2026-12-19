"""
Forklift Disruption Evaluation Experiment for D-ITAGS.

Evaluates the D-ITAGS system under the scenario defined in the research concept note:
"Disruption-Aware Role Reallocation and Schedule Restructuring in a
Heterogeneous Warehouse Robot Team"

Scenario:
    - Fleet: 10 Forklifts + 10 iw.hub AMRs + 4 Drones (24 robots)
    - Three-phase workflow: Transport -> Stacking -> Sorting across 2 receiving waves (8 pallets = 24 tasks)
    - Disruption: 6 of 10 forklifts disabled mid-shift at t = 30.0s
    - Enforces strict causal post-disruption scheduling (completed & uninterrupted active tasks locked,
      unstarted tasks constrained to s_j >= t_disrupt).

Evaluation Strategies:
    1. BASELINE (Pre-disruption): Initial D-ITAGS allocation with full 24-robot fleet.
    2. TARGETED REPAIR: Native D-ITAGS incremental repair after 6 forklift failures.
    3. FULL REPLANNING: Complete reallocation of remaining work from scratch at t = 30.0s.
    4. ADAPTIVE ROLE REALLOCATION: Closed-form bottleneck-aware cross-role offloading via TargetedRepairModule.
"""

import os
import sys
import json
import copy
import time
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field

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
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.heuristics import compute_apr, compute_nsq, compute_tetaq
from warehouse_ditags.visualization.stats_plotter import (
    plot_gantt_chart,
    plot_strategy_comparison_dashboard,
    plot_warehouse_spatial_trajectories,
)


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
    gbfs_nodes_expanded: int = 0
    milp_calls: int = 0
    idle_robot_count: int = 0
    active_robot_count: int = 0
    mean_forklift_utilization_pct: float = 0.0
    mean_iwhub_utilization_pct: float = 0.0
    mean_fleet_utilization_pct: float = 0.0
    transport_assigned_forklifts: int = 0
    transport_assigned_iwhubs: int = 0
    stacking_assigned_forklifts: int = 0
    stacking_assigned_iwhubs: int = 0
    sorting_assigned_iwhubs: int = 0
    sorting_assigned_forklifts: int = 0
    post_disruption_trans_fl: int = 0
    post_disruption_trans_iw: int = 0
    post_disruption_stack_fl: int = 0
    post_disruption_sort_iw: int = 0
    eligibility_violations: int = 0


def load_problem(problem_json_path: str) -> Dict[str, Any]:
    with open(problem_json_path, "r") as f:
        return json.load(f)


def build_fleet(problem: Dict[str, Any]) -> Fleet:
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
    tasks = []
    for t_data in problem["tasks"]:
        init_cfg = t_data["initial_configuration"]
        term_cfg = t_data["terminal_configuration"]
        task = Task(
            id=t_data["name"],
            name=t_data["name"],
            duration=t_data["duration"],
            desired_traits=list(t_data["desired_traits"]),
            initial_pose=(init_cfg["x"], init_cfg["y"], init_cfg.get("yaw", 0.0)),
            terminal_pose=(term_cfg["x"], term_cfg["y"], term_cfg.get("yaw", 0.0)),
            mp_index=t_data.get("mp_index", 0),
            task_type=t_data.get("task_type", ""),
            release_time=float(t_data.get("release_time", 0.0))
        )
        tasks.append(task)

    precedence = [(p[0], p[1]) for p in problem.get("precedence_constraints", [])]
    return tasks, precedence


def count_reassignments(
    old_assignment: Dict[str, List[str]],
    new_assignment: Dict[str, List[str]]
) -> int:
    changes = 0
    all_task_ids = set(old_assignment.keys()) | set(new_assignment.keys())
    for tid in all_task_ids:
        old_robots = set(old_assignment.get(tid, []))
        new_robots = set(new_assignment.get(tid, []))
        changes += len(old_robots.symmetric_difference(new_robots))
    return changes


def analyse_metrics(
    schedule: Schedule,
    assignment: Dict[str, List[str]],
    problem: Dict[str, Any],
    fleet: Fleet,
    failed_robot_ids: List[str],
    frozen_task_ids: List[str]
) -> Dict[str, Any]:
    failed_set = set(failed_robot_ids)
    frozen_set = set(frozen_task_ids)
    op_robots = {rid: r for rid, r in fleet.robots.items() if rid not in failed_set}
    makespan = max(schedule.makespan if schedule else 1.0, 1e-6)

    transport_fl, transport_iw = set(), set()
    stacking_fl, stacking_iw = set(), set()
    sorting_iw, sorting_fl = set(), set()
    post_trans_fl = post_trans_iw = post_stack_fl = post_sort_iw = 0
    violations = 0

    busy_fl = 0.0
    busy_iw = 0.0
    participating_op = set()

    for t_data in problem["tasks"]:
        tid = t_data["name"]
        ttype = t_data.get("task_type", "")
        dur = float(t_data["duration"])
        is_post = tid not in frozen_set
        for r_id in assignment.get(tid, []):
            if r_id not in fleet.robots:
                continue
            spec = fleet.robots[r_id].species_name
            if r_id in op_robots:
                participating_op.add(r_id)
                if spec == "forklift":
                    busy_fl += dur
                elif spec == "iwhub":
                    busy_iw += dur

            if spec == "iwhub":
                if ttype == "transport":
                    transport_iw.add(r_id)
                    if is_post:
                        post_trans_iw += 1
                elif ttype == "sorting":
                    sorting_iw.add(r_id)
                    if is_post:
                        post_sort_iw += 1
                elif ttype == "stacking":
                    stacking_iw.add(r_id)
                    violations += 1
            elif spec == "forklift":
                if ttype == "transport":
                    transport_fl.add(r_id)
                    if is_post:
                        post_trans_fl += 1
                elif ttype == "stacking":
                    stacking_fl.add(r_id)
                    if is_post:
                        post_stack_fl += 1
                elif ttype == "sorting":
                    sorting_fl.add(r_id)
                    violations += 1

    n_op_fl = sum(1 for r in op_robots.values() if r.species_name == "forklift")
    n_op_iw = sum(1 for r in op_robots.values() if r.species_name == "iwhub")
    n_op_ground = max(n_op_fl + n_op_iw, 1)

    return {
        "active_count": len(participating_op),
        "idle_count": len(op_robots) - len(participating_op),
        "mean_fl_util": (busy_fl / (max(n_op_fl, 1) * makespan)) * 100.0,
        "mean_iw_util": (busy_iw / (max(n_op_iw, 1) * makespan)) * 100.0,
        "mean_fleet_util": ((busy_fl + busy_iw) / (n_op_ground * makespan)) * 100.0,
        "transport_forklifts": len(transport_fl),
        "transport_iwhubs": len(transport_iw),
        "stacking_forklifts": len(stacking_fl),
        "stacking_iwhubs": len(stacking_iw),
        "sorting_iwhubs": len(sorting_iw),
        "sorting_forklifts": len(sorting_fl),
        "post_trans_fl": post_trans_fl,
        "post_trans_iw": post_trans_iw,
        "post_stack_fl": post_stack_fl,
        "post_sort_iw": post_sort_iw,
        "violations": violations,
    }


def apply_causal_disruption_locks(
    tasks: List[Task],
    baseline_schedule: Schedule,
    baseline_assignment: Dict[str, List[str]],
    failed_robots: List[str],
    t_disrupt: float
) -> Tuple[List[str], List[str], List[str]]:
    """
    Freezes completed tasks (et <= t_disrupt) and uninterrupted active tasks on surviving robots,
    while unlocking tasks interrupted mid-execution by failed robots.
    """
    failed_set = set(failed_robots)
    completed_ids, uninterrupted_active_ids, pending_or_interrupted_ids = [], [], []

    for t in tasks:
        st = baseline_schedule.task_start_times.get(t.id, 0.0)
        et = baseline_schedule.task_end_times.get(t.id, 0.0)
        assigned = baseline_assignment.get(t.id, [])
        has_failed = any(r in failed_set for r in assigned)

        if et <= t_disrupt + 1e-6:
            t.is_completed = True
            t.locked_start_time = st
            completed_ids.append(t.id)
        elif st <= t_disrupt < et and not has_failed:
            t.is_in_progress = True
            t.locked_start_time = st
            uninterrupted_active_ids.append(t.id)
        else:
            t.is_completed = False
            t.is_in_progress = False
            t.locked_start_time = None
            pending_or_interrupted_ids.append(t.id)

    return completed_ids, uninterrupted_active_ids, pending_or_interrupted_ids


def run_forklift_disruption_experiment(
    problem_json_path: str,
    output_dir: str = None
) -> List[StrategyResult]:
    if output_dir is None:
        output_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(output_dir, exist_ok=True)

    problem = load_problem(problem_json_path)
    disruption = problem["disruption_scenario"]
    t_disrupt = float(disruption["disruption_time"])
    failed_robots = disruption["failed_robots"]

    print("=" * 82)
    print("  FORKLIFT DISRUPTION EXPERIMENT (CAUSAL MULTI-WAVE EVALUATION)")
    print("  Disruption-Aware Role Reallocation & Schedule Restructuring")
    print("=" * 82)
    print(f"  Domain     : {problem['domain_name']}")
    print(f"  Fleet      : 10 Forklifts + 10 iw.hub AMRs + 4 Drones = 24 robots")
    print(f"  Tasks      : {len(problem['tasks'])} tasks ({len(problem['tasks']) // 3} pallets x 3 phases)")
    print(f"  Disruption : {disruption['description']} at t = {t_disrupt:.1f}s")
    print(f"  Failed FLs : {failed_robots}\n")

    results: List[StrategyResult] = []

    # 1. BASELINE
    fleet_base = build_fleet(problem)
    tasks_base, prec_base = build_tasks(problem)
    sim_base = WarehouseSimulator(fleet=fleet_base, alpha=0.3)
    sim_base.gbfs.reset_stats()
    sim_base.scheduler.reset_stats()
    for t in tasks_base:
        sim_base.add_task(t)
    for u, v in prec_base:
        sim_base.add_precedence(u, v)

    t0 = time.time()
    sim_base.solve_initial_allocation()
    base_time = time.time() - t0
    base_node = sim_base.current_allocation_node

    res_base = StrategyResult(name="BASELINE (Full Fleet)")
    if base_node and base_node.schedule:
        m = analyse_metrics(base_node.schedule, base_node.assignment, problem, fleet_base, [], [])
        res_base.makespan = base_node.schedule.makespan
        res_base.apr = base_node.apr
        res_base.nsq = base_node.nsq
        res_base.tetaq = base_node.tetaq
        res_base.computation_time_sec = base_time
        res_base.task_assignments = copy.deepcopy(base_node.assignment)
        res_base.schedule = base_node.schedule
        res_base.node = base_node
        res_base.solver_status = base_node.schedule.solver_status
        res_base.gbfs_nodes_expanded = sim_base.gbfs.nodes_expanded
        res_base.milp_calls = sim_base.scheduler.milp_calls
        res_base.active_robot_count = m["active_count"]
        res_base.idle_robot_count = m["idle_count"]
        res_base.mean_forklift_utilization_pct = m["mean_fl_util"]
        res_base.mean_iwhub_utilization_pct = m["mean_iw_util"]
        res_base.mean_fleet_utilization_pct = m["mean_fleet_util"]
        res_base.transport_assigned_forklifts = m["transport_forklifts"]
        res_base.transport_assigned_iwhubs = m["transport_iwhubs"]
        res_base.stacking_assigned_forklifts = m["stacking_forklifts"]
        res_base.stacking_assigned_iwhubs = m["stacking_iwhubs"]
        res_base.sorting_assigned_iwhubs = m["sorting_iwhubs"]
        res_base.sorting_assigned_forklifts = m["sorting_forklifts"]
        res_base.eligibility_violations = m["violations"]
    results.append(res_base)
    baseline_assignment = copy.deepcopy(res_base.task_assignments)

    # 2. TARGETED REPAIR (D-ITAGS)
    fleet_rep = build_fleet(problem)
    tasks_rep, prec_rep = build_tasks(problem)
    comp_ids, active_ids, _ = apply_causal_disruption_locks(
        tasks_rep, res_base.schedule, baseline_assignment, failed_robots, t_disrupt
    )
    frozen_ids = comp_ids + active_ids

    sim_rep = WarehouseSimulator(fleet=fleet_rep, alpha=0.3)
    sim_rep.gbfs.reset_stats()
    sim_rep.scheduler.reset_stats()
    sim_rep.scheduler.current_time = t_disrupt
    for t in tasks_rep:
        sim_rep.add_task(t)
    for u, v in prec_rep:
        sim_rep.add_precedence(u, v)

    rep_node = copy.deepcopy(res_base.node)
    t_rep_start = time.time()
    for i, rid in enumerate(failed_robots):
        ev = RepairEvent(
            event_type=EventType.AGENT_FAILURE,
            timestamp=t_disrupt,
            robot_id=rid,
            details={"reason": "mechanical_failure", "batch_index": i}
        )
        rep_node = sim_rep.repair_module.handle_event(ev, tasks_rep, prec_rep, rep_node)
    rep_time = time.time() - t_rep_start

    res_rep = StrategyResult(name="TARGETED REPAIR")
    if rep_node and rep_node.schedule:
        m = analyse_metrics(rep_node.schedule, rep_node.assignment, problem, fleet_rep, failed_robots, frozen_ids)
        res_rep.makespan = rep_node.schedule.makespan
        res_rep.apr = rep_node.apr
        res_rep.nsq = rep_node.nsq
        res_rep.tetaq = rep_node.tetaq
        res_rep.computation_time_sec = rep_time
        res_rep.num_reassignments = count_reassignments(baseline_assignment, rep_node.assignment)
        res_rep.task_assignments = copy.deepcopy(rep_node.assignment)
        res_rep.schedule = rep_node.schedule
        res_rep.node = rep_node
        res_rep.solver_status = rep_node.schedule.solver_status
        res_rep.gbfs_nodes_expanded = sim_rep.gbfs.nodes_expanded
        res_rep.milp_calls = sim_rep.scheduler.milp_calls
        res_rep.active_robot_count = m["active_count"]
        res_rep.idle_robot_count = m["idle_count"]
        res_rep.mean_forklift_utilization_pct = m["mean_fl_util"]
        res_rep.mean_iwhub_utilization_pct = m["mean_iw_util"]
        res_rep.mean_fleet_utilization_pct = m["mean_fleet_util"]
        res_rep.transport_assigned_forklifts = m["transport_forklifts"]
        res_rep.transport_assigned_iwhubs = m["transport_iwhubs"]
        res_rep.stacking_assigned_forklifts = m["stacking_forklifts"]
        res_rep.stacking_assigned_iwhubs = m["stacking_iwhubs"]
        res_rep.sorting_assigned_iwhubs = m["sorting_iwhubs"]
        res_rep.sorting_assigned_forklifts = m["sorting_forklifts"]
        res_rep.post_disruption_trans_fl = m["post_trans_fl"]
        res_rep.post_disruption_trans_iw = m["post_trans_iw"]
        res_rep.post_disruption_stack_fl = m["post_stack_fl"]
        res_rep.post_disruption_sort_iw = m["post_sort_iw"]
        res_rep.eligibility_violations = m["violations"]
    results.append(res_rep)

    # 3. FULL REPLANNING (From Scratch on Remaining Unfinished Tasks)
    fleet_fr = build_fleet(problem)
    for rid in failed_robots:
        if rid in fleet_fr.robots:
            fleet_fr.robots[rid].state = RobotState.FAILED
    tasks_fr, prec_fr = build_tasks(problem)
    apply_causal_disruption_locks(
        tasks_fr, res_base.schedule, baseline_assignment, failed_robots, t_disrupt
    )

    sim_fr = WarehouseSimulator(fleet=fleet_fr, alpha=0.3)
    sim_fr.gbfs.reset_stats()
    sim_fr.scheduler.reset_stats()
    sim_fr.scheduler.current_time = t_disrupt
    for t in tasks_fr:
        sim_fr.add_task(t)
    for u, v in prec_fr:
        sim_fr.add_precedence(u, v)

    seed_fr = {
        t.id: (copy.deepcopy(baseline_assignment.get(t.id, [])) if t.id in frozen_ids else [])
        for t in tasks_fr
    }
    c_lb, c_ub = compute_makespan_bounds(tasks_fr)
    t_fr_start = time.time()
    fr_seed_sched = sim_fr.scheduler.schedule(tasks_fr, prec_fr, seed_fr)
    fr_seed_apr = compute_apr(tasks_fr, seed_fr, fleet_fr)
    fr_seed_nsq = compute_nsq(fr_seed_sched.makespan, c_lb, c_ub)
    fr_root = AllocationNode(
        assignment=seed_fr,
        schedule=fr_seed_sched,
        apr=fr_seed_apr,
        nsq=fr_seed_nsq,
        tetaq=compute_tetaq(fr_seed_apr, fr_seed_nsq, 0.3),
        depth=0
    )
    fr_node = sim_fr.gbfs.search(tasks_fr, prec_fr, initial_node=fr_root)
    fr_time = time.time() - t_fr_start

    res_fr = StrategyResult(name="FULL REPLANNING")
    if fr_node and fr_node.schedule:
        m = analyse_metrics(fr_node.schedule, fr_node.assignment, problem, fleet_fr, failed_robots, frozen_ids)
        res_fr.makespan = fr_node.schedule.makespan
        res_fr.apr = fr_node.apr
        res_fr.nsq = fr_node.nsq
        res_fr.tetaq = fr_node.tetaq
        res_fr.computation_time_sec = fr_time
        res_fr.num_reassignments = count_reassignments(baseline_assignment, fr_node.assignment)
        res_fr.task_assignments = copy.deepcopy(fr_node.assignment)
        res_fr.schedule = fr_node.schedule
        res_fr.node = fr_node
        res_fr.solver_status = fr_node.schedule.solver_status
        res_fr.gbfs_nodes_expanded = sim_fr.gbfs.nodes_expanded
        res_fr.milp_calls = sim_fr.scheduler.milp_calls
        res_fr.active_robot_count = m["active_count"]
        res_fr.idle_robot_count = m["idle_count"]
        res_fr.mean_forklift_utilization_pct = m["mean_fl_util"]
        res_fr.mean_iwhub_utilization_pct = m["mean_iw_util"]
        res_fr.mean_fleet_utilization_pct = m["mean_fleet_util"]
        res_fr.transport_assigned_forklifts = m["transport_forklifts"]
        res_fr.transport_assigned_iwhubs = m["transport_iwhubs"]
        res_fr.stacking_assigned_forklifts = m["stacking_forklifts"]
        res_fr.stacking_assigned_iwhubs = m["stacking_iwhubs"]
        res_fr.sorting_assigned_iwhubs = m["sorting_iwhubs"]
        res_fr.sorting_assigned_forklifts = m["sorting_forklifts"]
        res_fr.post_disruption_trans_fl = m["post_trans_fl"]
        res_fr.post_disruption_trans_iw = m["post_trans_iw"]
        res_fr.post_disruption_stack_fl = m["post_stack_fl"]
        res_fr.post_disruption_sort_iw = m["post_sort_iw"]
        res_fr.eligibility_violations = m["violations"]
    results.append(res_fr)

    # 4. BOTTLENECK-AWARE ADAPTIVE ROLE REALLOCATION
    fleet_ar = build_fleet(problem)
    tasks_ar, prec_ar = build_tasks(problem)
    apply_causal_disruption_locks(
        tasks_ar, res_base.schedule, baseline_assignment, failed_robots, t_disrupt
    )
    sim_ar = WarehouseSimulator(fleet=fleet_ar, alpha=0.3)
    sim_ar.gbfs.reset_stats()
    sim_ar.scheduler.reset_stats()
    for t in tasks_ar:
        sim_ar.add_task(t)
    for u, v in prec_ar:
        sim_ar.add_precedence(u, v)

    t_ar_start = time.time()
    ar_node, ar_diag = sim_ar.repair_module.adaptive_role_reallocation(
        failed_robot_ids=failed_robots,
        disruption_time=t_disrupt,
        tasks=tasks_ar,
        precedence_constraints=prec_ar,
        current_node=copy.deepcopy(res_base.node)
    )
    ar_time = time.time() - t_ar_start

    res_ar = StrategyResult(name="ADAPTIVE ROLE REALLOCATION")
    if ar_node and ar_node.schedule:
        m = analyse_metrics(ar_node.schedule, ar_node.assignment, problem, fleet_ar, failed_robots, frozen_ids)
        res_ar.makespan = ar_node.schedule.makespan
        res_ar.apr = ar_node.apr
        res_ar.nsq = ar_node.nsq
        res_ar.tetaq = ar_node.tetaq
        res_ar.computation_time_sec = ar_time
        res_ar.num_reassignments = count_reassignments(baseline_assignment, ar_node.assignment)
        res_ar.task_assignments = copy.deepcopy(ar_node.assignment)
        res_ar.schedule = ar_node.schedule
        res_ar.node = ar_node
        res_ar.solver_status = ar_node.schedule.solver_status
        res_ar.gbfs_nodes_expanded = sim_ar.gbfs.nodes_expanded
        res_ar.milp_calls = sim_ar.scheduler.milp_calls
        res_ar.active_robot_count = m["active_count"]
        res_ar.idle_robot_count = m["idle_count"]
        res_ar.mean_forklift_utilization_pct = m["mean_fl_util"]
        res_ar.mean_iwhub_utilization_pct = m["mean_iw_util"]
        res_ar.mean_fleet_utilization_pct = m["mean_fleet_util"]
        res_ar.transport_assigned_forklifts = m["transport_forklifts"]
        res_ar.transport_assigned_iwhubs = m["transport_iwhubs"]
        res_ar.stacking_assigned_forklifts = m["stacking_forklifts"]
        res_ar.stacking_assigned_iwhubs = m["stacking_iwhubs"]
        res_ar.sorting_assigned_iwhubs = m["sorting_iwhubs"]
        res_ar.sorting_assigned_forklifts = m["sorting_forklifts"]
        res_ar.post_disruption_trans_fl = m["post_trans_fl"]
        res_ar.post_disruption_trans_iw = m["post_trans_iw"]
        res_ar.post_disruption_stack_fl = m["post_stack_fl"]
        res_ar.post_disruption_sort_iw = m["post_sort_iw"]
        res_ar.eligibility_violations = m["violations"]
    results.append(res_ar)

    # Summary Table
    print("─" * 98)
    print(f"{'Strategy':<28} {'Makespan':>9} {'Comp(s)':>9} {'Nodes':>6} {'MILP':>6} {'Churn':>6} "
          f"{'PostTrans(FL/IW)':>17} {'Violations':>10}")
    print("─" * 98)
    for r in results:
        pt = f"{r.post_disruption_trans_fl}/{r.post_disruption_trans_iw}" if r.name != "BASELINE (Full Fleet)" else "N/A"
        print(f"{r.name:<28} {r.makespan:>8.2f}s {r.computation_time_sec:>8.4f}s {r.gbfs_nodes_expanded:>6d} "
              f"{r.milp_calls:>6d} {r.num_reassignments:>6d} {pt:>17} {r.eligibility_violations:>10d}")
    print("─" * 98)
    print(f"  Bottleneck Analyzer -> FL Stacking Load: {ar_diag['beta_fl_excl']:.1f}s/FL | "
          f"IW Sorting Load: {ar_diag['beta_iw_excl']:.1f}s/IW | "
          f"Analytical p_IW*: {ar_diag['optimal_iw_transport_share']*100:.1f}%")

    # Export Gantt charts & Comparative Dashboard
    gantt_specs = [
        (res_base, tasks_base, fleet_base, [], None, "gantt_baseline_full_fleet.png"),
        (res_rep, tasks_rep, fleet_rep, failed_robots, t_disrupt, "gantt_targeted_repair.png"),
        (res_fr, tasks_fr, fleet_fr, failed_robots, t_disrupt, "gantt_full_replanning.png"),
        (res_ar, tasks_ar, fleet_ar, failed_robots, t_disrupt, "gantt_adaptive_role_reallocation.png"),
    ]
    for res_obj, t_list, fl_obj, f_rids, d_time, fname in gantt_specs:
        if res_obj.schedule:
            plot_gantt_chart(
                res_obj.schedule,
                t_list,
                output_path=os.path.join(output_dir, fname),
                fleet=fl_obj,
                failed_robots=f_rids,
                disruption_time=d_time,
                title=f"24-Robot Benchmark — {res_obj.name}"
            )

    dashboard_records = [
        {
            "strategy": r.name,
            "makespan_sec": r.makespan,
            "computation_time_sec": r.computation_time_sec,
            "reassignments": r.num_reassignments,
            "gbfs_nodes_expanded": r.gbfs_nodes_expanded,
            "milp_calls": r.milp_calls,
            "post_disruption_trans_fl": r.post_disruption_trans_fl,
            "post_disruption_trans_iw": r.post_disruption_trans_iw,
            "post_disruption_stack_fl": r.post_disruption_stack_fl,
            "post_disruption_sort_iw": r.post_disruption_sort_iw,
            "schedule": r.schedule,
            "tasks": tasks_base,
            "fleet": fleet_base if idx == 0 else fleet_ar,
            "failed_robots": [] if idx == 0 else failed_robots,
        }
        for idx, r in enumerate(results)
    ]
    plot_strategy_comparison_dashboard(
        dashboard_records,
        disruption_time=t_disrupt,
        output_path=os.path.join(output_dir, "forklift_disruption_comparison_dashboard.png"),
        title="24-Robot Forklift Disruption Benchmark: Resilience & Role Reallocation Analysis"
    )
    if res_ar.schedule:
        plot_warehouse_spatial_trajectories(
            warehouse_map=sim_ar.warehouse_map,
            fleet=fleet_ar,
            prm_planner=sim_ar.prm_planner,
            schedule=res_ar.schedule,
            tasks=tasks_ar,
            output_path=os.path.join(output_dir, "forklift_disruption_spatial_routes.png"),
            failed_robots=failed_robots,
            title="Adaptive Role Reallocation — Collision-Free PRM Trajectories (6 Forklifts Failed)"
        )

    results_json = {
        "experiment": "forklift_disruption",
        "fleet": {"drones": 4, "forklifts": 10, "iwhubs": 10},
        "disruption": {"forklifts_disabled": len(failed_robots), "time": t_disrupt},
        "bottleneck_diagnostics": ar_diag,
        "strategies": [
            {
                "name": r.name,
                "makespan": round(r.makespan, 2),
                "apr": round(r.apr, 6),
                "nsq": round(r.nsq, 6),
                "tetaq": round(r.tetaq, 6),
                "computation_time_sec": round(r.computation_time_sec, 4),
                "gbfs_nodes_expanded": r.gbfs_nodes_expanded,
                "milp_calls": r.milp_calls,
                "num_reassignments": r.num_reassignments,
                "active_robots": r.active_robot_count,
                "idle_robots": r.idle_robot_count,
                "mean_forklift_utilization_pct": round(r.mean_forklift_utilization_pct, 2),
                "mean_iwhub_utilization_pct": round(r.mean_iwhub_utilization_pct, 2),
                "transport_forklifts": r.transport_assigned_forklifts,
                "transport_iwhubs": r.transport_assigned_iwhubs,
                "stacking_forklifts": r.stacking_assigned_forklifts,
                "stacking_iwhubs": r.stacking_assigned_iwhubs,
                "sorting_iwhubs": r.sorting_assigned_iwhubs,
                "sorting_forklifts": r.sorting_assigned_forklifts,
                "post_disruption_trans_fl": r.post_disruption_trans_fl,
                "post_disruption_trans_iw": r.post_disruption_trans_iw,
                "eligibility_violations": r.eligibility_violations,
                "solver_status": r.solver_status,
            }
            for r in results
        ],
    }
    results_path = os.path.join(output_dir, "forklift_disruption_results.json")
    with open(results_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"  Saved results & charts to: {output_dir}\n")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Forklift Disruption D-ITAGS Experiment")
    parser.add_argument(
        "--problem", type=str,
        default=os.path.join(SCRIPT_DIR, "problems", "forklift_disruption_scenario.json")
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=os.path.join(SCRIPT_DIR, "results")
    )
    args = parser.parse_args()
    run_forklift_disruption_experiment(args.problem, args.output_dir)
