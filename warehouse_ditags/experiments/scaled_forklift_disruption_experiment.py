"""
Scaled Forklift Disruption Evaluation Experiment for D-ITAGS (Ground Fleet).

Evaluates the D-ITAGS multi-robot system under a scaled multi-wave logistics warehouse benchmark:
    - Fleet: 14 Forklifts + 14 iw.hub AMRs = 28 ground robots
    - Missions: 12 Pallets x 3 phases = 36 tasks (Wave 1 at t=0.0s, Wave 2 at t=28.0s)
    - Disruption: Catastrophic breakdown of 8 of 14 forklifts at t = 35.0s (57% forklift loss).
    - Operational Fleet post-disruption: 20 robots (6 Forklifts, 14 iw.hubs).
    - Strict Causal Timing: Completed & uninterrupted active tasks at t = 35.0s are locked;
      interrupted & unstarted tasks are scheduled causally at s_j >= 35.0s.

Exports publication Gantt charts, a 4-panel strategy comparison dashboard,
and a 2D spatial PRM warehouse trajectory map.
"""

import os
import sys
import json
import copy
import time
from typing import Dict, Any, List, Tuple, Optional, Set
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
    """Holds detailed evaluation and profiling metrics for a recovery strategy."""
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
    candidate_allocations_evaluated: int = 0
    milp_calls: int = 0
    total_milp_solve_time_sec: float = 0.0
    avg_milp_solve_time_sec: float = 0.0
    solver_time_limit_sec: float = 1.0
    solver_mip_gap: float = 1e-4

    total_fleet_size: int = 28
    failed_robot_count: int = 0
    operational_fleet_size: int = 28

    participating_forklifts: int = 0
    participating_iwhubs: int = 0
    total_participating_robots: int = 0
    completely_idle_robots: int = 0

    total_busy_time_fl_sec: float = 0.0
    total_busy_time_iw_sec: float = 0.0
    total_fleet_busy_time_sec: float = 0.0
    mean_forklift_utilization_pct: float = 0.0
    mean_iwhub_utilization_pct: float = 0.0
    mean_fleet_utilization_pct: float = 0.0

    post_disruption_trans_fl: int = 0
    post_disruption_trans_iw: int = 0
    post_disruption_stack_fl: int = 0
    post_disruption_stack_iw: int = 0
    post_disruption_sort_iw: int = 0
    post_disruption_sort_fl: int = 0

    cumulative_trans_fl: int = 0
    cumulative_trans_iw: int = 0
    cumulative_stack_fl: int = 0
    cumulative_stack_iw: int = 0
    cumulative_sort_iw: int = 0
    cumulative_sort_fl: int = 0

    eligibility_violations: int = 0
    serial_latency_penalized_makespan: float = 0.0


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
    fleet = Fleet(species_dict=species_dict)
    for r_data in problem["robots"]:
        fleet.add_robot(
            species_name=r_data["species"],
            x=r_data["initial_pose"][0],
            y=r_data["initial_pose"][1],
            yaw=r_data["initial_pose"][2],
            robot_id=r_data["name"]
        )
    return fleet


def build_tasks(problem: Dict[str, Any]) -> Tuple[List[Task], List[Tuple[str, str]]]:
    tasks = []
    for t_data in problem["tasks"]:
        t = Task(
            id=t_data["name"],
            name=t_data["name"],
            initial_pose=(
                t_data["initial_configuration"]["x"],
                t_data["initial_configuration"]["y"],
                t_data["initial_configuration"]["yaw"]
            ),
            terminal_pose=(
                t_data["terminal_configuration"]["x"],
                t_data["terminal_configuration"]["y"],
                t_data["terminal_configuration"]["yaw"]
            ),
            duration=t_data["duration"],
            desired_traits=list(t_data["desired_traits"]),
            task_type=t_data.get("task_type", ""),
            release_time=float(t_data.get("release_time", 0.0))
        )
        tasks.append(t)
    precedence = [tuple(edge) for edge in problem["precedence_constraints"]]
    return tasks, precedence


def count_reassignments(
    old_assignment: Dict[str, List[str]],
    new_assignment: Dict[str, List[str]]
) -> int:
    all_tids = set(old_assignment.keys()) | set(new_assignment.keys())
    changes = 0
    for tid in all_tids:
        old_r = set(old_assignment.get(tid, []))
        new_r = set(new_assignment.get(tid, []))
        changes += len(old_r.symmetric_difference(new_r))
    return changes


def apply_causal_locks(
    tasks: List[Task],
    baseline_schedule: Schedule,
    baseline_assignment: Dict[str, List[str]],
    failed_robot_ids: List[str],
    t_disrupt: float
) -> Tuple[List[str], List[str], List[str]]:
    """
    Applies causal pre-disruption locks at t = t_disrupt:
    - Completed tasks (et <= t_disrupt): is_completed=True, locked_start_time=st.
    - Active tasks on surviving robots (st <= t_disrupt < et): is_in_progress=True, locked_start_time=st.
    - Interrupted tasks on failed robots or pending tasks (st > t_disrupt): unlocked for post-disruption scheduling.
    """
    failed_set = set(failed_robot_ids)
    completed_ids, active_surviving_ids, reconsidered_ids = [], [], []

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
            active_surviving_ids.append(t.id)
        else:
            t.is_completed = False
            t.is_in_progress = False
            t.locked_start_time = None
            reconsidered_ids.append(t.id)

    return completed_ids, active_surviving_ids, reconsidered_ids


def compute_utilization_and_accounting(
    schedule: Schedule,
    assignment: Dict[str, List[str]],
    problem: Dict[str, Any],
    fleet: Fleet,
    failed_robot_ids: List[str],
    frozen_task_ids: List[str]
) -> Dict[str, Any]:
    """
    Computes time-dependent active utilization and full pre/post-disruption task accounting.
    Because failed robots are retained in `fleet.robots` with `RobotState.FAILED` (rather than deleted),
    all 36 cumulative tasks are accurately accounted for without losing pre-disruption completed work.
    """
    failed_set = set(failed_robot_ids)
    operational_robots = {r_id: r for r_id, r in fleet.robots.items() if r_id not in failed_set}
    num_op = len(operational_robots)
    makespan = max(schedule.makespan, 1e-6) if schedule else 1.0

    task_dict = {t["name"]: t for t in problem["tasks"]}
    task_types = {t["name"]: t.get("task_type", "") for t in problem["tasks"]}

    robot_busy_times: Dict[str, float] = {r_id: 0.0 for r_id in operational_robots}
    participating_robots: Set[str] = set()

    for tid, r_list in assignment.items():
        if tid in task_dict:
            dur = task_dict[tid]["duration"]
            for r_id in r_list:
                if r_id in robot_busy_times:
                    robot_busy_times[r_id] += dur
                    participating_robots.add(r_id)

    participating_fl = set()
    participating_iw = set()
    fl_busy_total = 0.0
    iw_busy_total = 0.0
    num_op_fl = 0
    num_op_iw = 0

    for r_id, r in operational_robots.items():
        b_time = robot_busy_times[r_id]
        if r.species_name == "forklift":
            num_op_fl += 1
            fl_busy_total += b_time
            if b_time > 0:
                participating_fl.add(r_id)
        elif r.species_name == "iwhub":
            num_op_iw += 1
            iw_busy_total += b_time
            if b_time > 0:
                participating_iw.add(r_id)

    total_busy = fl_busy_total + iw_busy_total
    mean_fl_util = (fl_busy_total / (max(num_op_fl, 1) * makespan)) * 100.0
    mean_iw_util = (iw_busy_total / (max(num_op_iw, 1) * makespan)) * 100.0
    mean_fleet_util = (total_busy / (max(num_op, 1) * makespan)) * 100.0

    frozen_set = set(frozen_task_ids)
    post_trans_fl = post_trans_iw = 0
    post_stack_fl = post_stack_iw = 0
    post_sort_iw = post_sort_fl = 0

    cum_trans_fl = cum_trans_iw = 0
    cum_stack_fl = cum_stack_iw = 0
    cum_sort_iw = cum_sort_fl = 0
    violations = 0

    for tid, r_list in assignment.items():
        ttype = task_types.get(tid, "")
        is_post = (tid not in frozen_set)

        for r_id in r_list:
            if r_id in fleet.robots:
                spec = fleet.robots[r_id].species_name
                if ttype == "transport":
                    if spec == "forklift":
                        cum_trans_fl += 1
                        if is_post:
                            post_trans_fl += 1
                    elif spec == "iwhub":
                        cum_trans_iw += 1
                        if is_post:
                            post_trans_iw += 1
                elif ttype == "stacking":
                    if spec == "forklift":
                        cum_stack_fl += 1
                        if is_post:
                            post_stack_fl += 1
                    elif spec == "iwhub":
                        cum_stack_iw += 1
                        violations += 1
                        if is_post:
                            post_stack_iw += 1
                elif ttype == "sorting":
                    if spec == "iwhub":
                        cum_sort_iw += 1
                        if is_post:
                            post_sort_iw += 1
                    elif spec == "forklift":
                        cum_sort_fl += 1
                        violations += 1
                        if is_post:
                            post_sort_fl += 1

    return {
        "num_operational": num_op,
        "participating_count": len(participating_robots),
        "idle_count": num_op - len(participating_robots),
        "participating_fl": len(participating_fl),
        "participating_iw": len(participating_iw),
        "fl_busy_total": fl_busy_total,
        "iw_busy_total": iw_busy_total,
        "total_busy": total_busy,
        "mean_fl_util": mean_fl_util,
        "mean_iw_util": mean_iw_util,
        "mean_fleet_util": mean_fleet_util,
        "post_trans_fl": post_trans_fl,
        "post_trans_iw": post_trans_iw,
        "post_stack_fl": post_stack_fl,
        "post_stack_iw": post_stack_iw,
        "post_sort_iw": post_sort_iw,
        "post_sort_fl": post_sort_fl,
        "cum_trans_fl": cum_trans_fl,
        "cum_trans_iw": cum_trans_iw,
        "cum_stack_fl": cum_stack_fl,
        "cum_stack_iw": cum_stack_iw,
        "cum_sort_iw": cum_sort_iw,
        "cum_sort_fl": cum_sort_fl,
        "violations": violations
    }


def _populate_result(
    res: StrategyResult,
    node: AllocationNode,
    comp_time: float,
    sim: WarehouseSimulator,
    acct: Dict[str, Any],
    reassignments: int,
    failed_count: int
) -> None:
    res.makespan = node.schedule.makespan
    res.apr = node.apr
    res.nsq = node.nsq
    res.tetaq = node.tetaq
    res.computation_time_sec = comp_time
    res.num_reassignments = reassignments
    res.task_assignments = copy.deepcopy(node.assignment)
    res.schedule = node.schedule
    res.node = node
    res.solver_status = node.schedule.solver_status
    res.total_fleet_size = 28
    res.failed_robot_count = failed_count
    res.operational_fleet_size = 28 - failed_count

    res.gbfs_nodes_expanded = sim.gbfs.nodes_expanded
    res.candidate_allocations_evaluated = sim.gbfs.candidates_evaluated
    res.milp_calls = sim.scheduler.milp_calls
    res.total_milp_solve_time_sec = sim.scheduler.total_solve_time
    res.avg_milp_solve_time_sec = sim.scheduler.total_solve_time / max(sim.scheduler.milp_calls, 1)
    res.serial_latency_penalized_makespan = res.makespan + comp_time

    res.total_participating_robots = acct["participating_count"]
    res.completely_idle_robots = acct["idle_count"]
    res.participating_forklifts = acct["participating_fl"]
    res.participating_iwhubs = acct["participating_iw"]
    res.total_busy_time_fl_sec = acct["fl_busy_total"]
    res.total_busy_time_iw_sec = acct["iw_busy_total"]
    res.total_fleet_busy_time_sec = acct["total_busy"]
    res.mean_forklift_utilization_pct = acct["mean_fl_util"]
    res.mean_iwhub_utilization_pct = acct["mean_iw_util"]
    res.mean_fleet_utilization_pct = acct["mean_fleet_util"]
    res.post_disruption_trans_fl = acct["post_trans_fl"]
    res.post_disruption_trans_iw = acct["post_trans_iw"]
    res.post_disruption_stack_fl = acct["post_stack_fl"]
    res.post_disruption_stack_iw = acct["post_stack_iw"]
    res.post_disruption_sort_iw = acct["post_sort_iw"]
    res.post_disruption_sort_fl = acct["post_sort_fl"]
    res.cumulative_trans_fl = acct["cum_trans_fl"]
    res.cumulative_trans_iw = acct["cum_trans_iw"]
    res.cumulative_stack_fl = acct["cum_stack_fl"]
    res.cumulative_stack_iw = acct["cum_stack_iw"]
    res.cumulative_sort_iw = acct["cum_sort_iw"]
    res.cumulative_sort_fl = acct["cum_sort_fl"]
    res.eligibility_violations = acct["violations"]


def run_scaled_experiment(problem_json_path: str, output_dir: str = None) -> List[StrategyResult]:
    if output_dir is None:
        output_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(output_dir, exist_ok=True)

    problem = load_problem(problem_json_path)
    disruption = problem["disruption_scenario"]
    failed_forklifts = disruption["failed_robots"]
    t_disrupt = float(disruption["disruption_time"])

    print("=" * 88)
    print("  SCALED D-ITAGS MULTI-ROBOT EVALUATION EXPERIMENT (GROUND FLEET, CAUSAL TIMING)")
    print("  Explicit Manipulation Constraints (x_ij=0), Multi-Wave Arrivals & Solver Profiling")
    print("=" * 88)
    print("  Fleet Scale : 28 Ground Robots (14 Forklifts + 14 iw.hub AMRs)")
    print("  Workload    : 12 Pallets x 3 Phases = 36 Tasks (Wave 1 @ 0s, Wave 2 @ 28s)")
    print(f"  Disruption  : 8 of 14 Forklifts Fail at t = {t_disrupt:.1f}s (57% FL loss)")
    print(f"  Operational : 20 Robots (6 Forklifts + 14 iw.hubs)")
    print("=" * 88 + "\n")

    results: List[StrategyResult] = []

    # STRATEGY 1: BASELINE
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

    res_base = StrategyResult(name="BASELINE (Full Fleet, 28 Robots)")
    if sim_base.current_allocation_node and sim_base.current_allocation_node.schedule:
        node = sim_base.current_allocation_node
        acct = compute_utilization_and_accounting(node.schedule, node.assignment, problem, fleet_base, [], [])
        _populate_result(res_base, node, base_time, sim_base, acct, reassignments=0, failed_count=0)
    results.append(res_base)
    baseline_assignment = copy.deepcopy(res_base.task_assignments)

    # Causal state classification at t = 35.0s
    probe_tasks, _ = build_tasks(problem)
    completed_ids, active_surviving_ids, reconsidered_ids = apply_causal_locks(
        probe_tasks, res_base.schedule, baseline_assignment, failed_forklifts, t_disrupt
    )
    frozen_ids = completed_ids + active_surviving_ids

    print(f"  [Disruption Snapshot @ t = {t_disrupt:.1f}s]")
    print(f"    Completed & Frozen       : {len(completed_ids)} tasks")
    print(f"    Active on Healthy Robots : {len(active_surviving_ids)} tasks (continue uninterrupted)")
    print(f"    Interrupted / Pending    : {len(reconsidered_ids)} tasks (rescheduled causally at t >= {t_disrupt:.1f}s)\n")

    # STRATEGY 2: TARGETED REPAIR (D-ITAGS)
    fleet_rep = build_fleet(problem)
    tasks_rep, prec_rep = build_tasks(problem)
    apply_causal_locks(tasks_rep, res_base.schedule, baseline_assignment, failed_forklifts, t_disrupt)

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
    for i, robot_id in enumerate(failed_forklifts):
        ev = RepairEvent(
            event_type=EventType.AGENT_FAILURE,
            timestamp=t_disrupt,
            robot_id=robot_id,
            details={"reason": "hydraulic_breakdown", "batch_index": i}
        )
        rep_node = sim_rep.repair_module.handle_event(ev, tasks_rep, prec_rep, rep_node)
    rep_time = time.time() - t_rep_start

    res_rep = StrategyResult(name="TARGETED REPAIR (D-ITAGS)")
    if rep_node and rep_node.schedule:
        acct_rep = compute_utilization_and_accounting(
            rep_node.schedule, rep_node.assignment, problem, fleet_rep, failed_forklifts, frozen_ids
        )
        _populate_result(
            res_rep, rep_node, rep_time, sim_rep, acct_rep,
            reassignments=count_reassignments(baseline_assignment, rep_node.assignment),
            failed_count=len(failed_forklifts)
        )
    results.append(res_rep)

    # STRATEGY 3: FULL REPLANNING (From Scratch on Reconsidered Work)
    fleet_replan = build_fleet(problem)
    for r_id in failed_forklifts:
        if r_id in fleet_replan.robots:
            fleet_replan.robots[r_id].state = RobotState.FAILED

    tasks_replan, prec_replan = build_tasks(problem)
    apply_causal_locks(tasks_replan, res_base.schedule, baseline_assignment, failed_forklifts, t_disrupt)

    sim_replan = WarehouseSimulator(fleet=fleet_replan, alpha=0.3)
    sim_replan.gbfs.reset_stats()
    sim_replan.scheduler.reset_stats()
    sim_replan.scheduler.current_time = t_disrupt
    for t in tasks_replan:
        sim_replan.add_task(t)
    for u, v in prec_replan:
        sim_replan.add_precedence(u, v)

    initial_replan_assignment = {
        t.id: (copy.deepcopy(baseline_assignment.get(t.id, [])) if t.id in frozen_ids else [])
        for t in tasks_replan
    }
    c_lb, c_ub = compute_makespan_bounds(tasks_replan)
    t_replan_start = time.time()
    root_sched = sim_replan.scheduler.schedule(tasks_replan, prec_replan, initial_replan_assignment)
    root_apr = compute_apr(tasks_replan, initial_replan_assignment, fleet_replan)
    root_nsq = compute_nsq(root_sched.makespan, c_lb, c_ub)
    root_node = AllocationNode(
        assignment=initial_replan_assignment,
        schedule=root_sched,
        apr=root_apr,
        nsq=root_nsq,
        tetaq=compute_tetaq(root_apr, root_nsq, 0.3),
        depth=0
    )
    replan_node = sim_replan.gbfs.search(tasks_replan, prec_replan, initial_node=root_node)
    replan_time = time.time() - t_replan_start

    res_replan = StrategyResult(name="FULL REPLANNING (Scratch, 20 Robots)")
    if replan_node and replan_node.schedule:
        acct_rp = compute_utilization_and_accounting(
            replan_node.schedule, replan_node.assignment, problem, fleet_replan, failed_forklifts, frozen_ids
        )
        _populate_result(
            res_replan, replan_node, replan_time, sim_replan, acct_rp,
            reassignments=count_reassignments(baseline_assignment, replan_node.assignment),
            failed_count=len(failed_forklifts)
        )
    results.append(res_replan)

    # STRATEGY 4: BOTTLENECK-AWARE ADAPTIVE ROLE REALLOCATION
    fleet_adapt = build_fleet(problem)
    tasks_adapt, prec_adapt = build_tasks(problem)
    apply_causal_locks(tasks_adapt, res_base.schedule, baseline_assignment, failed_forklifts, t_disrupt)

    sim_adapt = WarehouseSimulator(fleet=fleet_adapt, alpha=0.3)
    sim_adapt.gbfs.reset_stats()
    sim_adapt.scheduler.reset_stats()
    for t in tasks_adapt:
        sim_adapt.add_task(t)
    for u, v in prec_adapt:
        sim_adapt.add_precedence(u, v)

    t_adapt_start = time.time()
    adapt_node, adapt_diag = sim_adapt.repair_module.adaptive_role_reallocation(
        failed_robot_ids=failed_forklifts,
        disruption_time=t_disrupt,
        tasks=tasks_adapt,
        precedence_constraints=prec_adapt,
        current_node=copy.deepcopy(res_base.node)
    )
    adapt_time = time.time() - t_adapt_start

    res_adapt = StrategyResult(name="ADAPTIVE ROLE REALLOCATION")
    if adapt_node and adapt_node.schedule:
        acct_ad = compute_utilization_and_accounting(
            adapt_node.schedule, adapt_node.assignment, problem, fleet_adapt, failed_forklifts, frozen_ids
        )
        _populate_result(
            res_adapt, adapt_node, adapt_time, sim_adapt, acct_ad,
            reassignments=count_reassignments(baseline_assignment, adapt_node.assignment),
            failed_count=len(failed_forklifts)
        )
    results.append(res_adapt)

    # Print Clean Comparative Summary
    print("─" * 108)
    print(f"{'Strategy':<36} {'Makespan':>9} {'Comp(s)':>9} {'Nodes':>6} {'MILP':>6} {'Churn':>6} "
          f"{'PostTrans(FL/IW)':>17} {'Util(FL/IW)':>14}")
    print("─" * 108)
    for r in results:
        pt = f"{r.post_disruption_trans_fl}/{r.post_disruption_trans_iw}" if "BASELINE" not in r.name else "N/A"
        ut = f"{r.mean_forklift_utilization_pct:.1f}%/{r.mean_iwhub_utilization_pct:.1f}%"
        print(f"{r.name:<36} {r.makespan:>8.2f}s {r.computation_time_sec:>8.4f}s {r.gbfs_nodes_expanded:>6d} "
              f"{r.milp_calls:>6d} {r.num_reassignments:>6d} {pt:>17} {ut:>14}")
    print("─" * 108)
    print(f"  Bottleneck Analyzer -> Exclusive Stacking Pressure: {adapt_diag['beta_fl_excl']:.1f}s/FL | "
          f"Sorting Pressure: {adapt_diag['beta_iw_excl']:.1f}s/IW | "
          f"Closed-Form p_IW*: {adapt_diag['optimal_iw_transport_share']*100:.1f}% "
          f"(Offloaded {adapt_diag['offloaded_transport_tasks']} transport tasks)\n")

    # Export Publication Gantt Charts
    chart_jobs = [
        (res_base, tasks_base, fleet_base, [], None, "ground_gantt_baseline.png",
         "Scaled Ground Baseline Schedule (28 Robots, 12 Pallets across 2 Waves)"),
        (res_rep, tasks_rep, fleet_rep, failed_forklifts, t_disrupt, "ground_gantt_targeted_repair.png",
         "Scaled Targeted Repair Schedule (8 Forklifts Failed @ t=35s, 20 Surviving Robots)"),
        (res_replan, tasks_replan, fleet_replan, failed_forklifts, t_disrupt, "ground_gantt_full_replanning.png",
         "Scaled Full Replanning Schedule (Causal Reschedule @ t=35s, 20 Surviving Robots)"),
        (res_adapt, tasks_adapt, fleet_adapt, failed_forklifts, t_disrupt, "ground_gantt_adaptive_reallocation.png",
         "Scaled Bottleneck-Aware Adaptive Role Reallocation (iw.hub Cross-Role Shift @ t=35s)"),
    ]
    for res_obj, t_list, fl_obj, f_rids, d_t, fname, title in chart_jobs:
        if res_obj.schedule:
            out_p = os.path.join(output_dir, fname)
            plot_gantt_chart(
                res_obj.schedule,
                t_list,
                output_path=out_p,
                fleet=fl_obj,
                failed_robots=f_rids,
                disruption_time=d_t,
                title=title
            )
            # Also keep scaled_gantt_* filenames updated for consistency
            scaled_alias = fname.replace("ground_gantt_", "scaled_gantt_")
            plot_gantt_chart(
                res_obj.schedule,
                t_list,
                output_path=os.path.join(output_dir, scaled_alias),
                fleet=fl_obj,
                failed_robots=f_rids,
                disruption_time=d_t,
                title=title
            )

    # Export 4-Panel Comparative Dashboard & Spatial PRM Trajectory Map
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
            "fleet": fleet_base if idx == 0 else fleet_adapt,
            "failed_robots": [] if idx == 0 else failed_forklifts,
        }
        for idx, r in enumerate(results)
    ]
    plot_strategy_comparison_dashboard(
        dashboard_records,
        disruption_time=t_disrupt,
        output_path=os.path.join(output_dir, "scaled_strategy_comparison_dashboard.png"),
        title="Scaled 28-Robot Warehouse Disruption Benchmark: Strategy Comparison Dashboard"
    )
    if res_adapt.schedule:
        plot_warehouse_spatial_trajectories(
            warehouse_map=sim_adapt.warehouse_map,
            fleet=fleet_adapt,
            prm_planner=sim_adapt.prm_planner,
            schedule=res_adapt.schedule,
            tasks=tasks_adapt,
            output_path=os.path.join(output_dir, "scaled_spatial_trajectories.png"),
            failed_robots=failed_forklifts,
            title="Scaled Warehouse Floorplan & Adaptive Role Reallocation PRM Trajectories"
        )

    # Save Structured Experiment Metrics JSON
    summary_data = []
    for r in results:
        summary_data.append({
            "strategy": r.name,
            "makespan_sec": round(r.makespan, 2),
            "apr": round(r.apr, 6),
            "nsq": round(r.nsq, 6),
            "tetaq": round(r.tetaq, 6),
            "computation_time_sec": round(r.computation_time_sec, 4),
            "reassignments": r.num_reassignments,
            "operational_robots": r.operational_fleet_size,
            "participating_robots": r.total_participating_robots,
            "completely_idle_robots": r.completely_idle_robots,
            "participating_fl": r.participating_forklifts,
            "participating_iw": r.participating_iwhubs,
            "gbfs_nodes_expanded": r.gbfs_nodes_expanded,
            "candidate_allocations_evaluated": r.candidate_allocations_evaluated,
            "milp_calls": r.milp_calls,
            "total_milp_solve_time_sec": round(r.total_milp_solve_time_sec, 4),
            "avg_milp_solve_time_sec": round(r.avg_milp_solve_time_sec, 4),
            "solver_time_limit_sec": r.solver_time_limit_sec,
            "solver_mip_gap": r.solver_mip_gap,
            "total_busy_time_fl_sec": round(r.total_busy_time_fl_sec, 2),
            "total_busy_time_iw_sec": round(r.total_busy_time_iw_sec, 2),
            "mean_forklift_utilization_pct": round(r.mean_forklift_utilization_pct, 2),
            "mean_iwhub_utilization_pct": round(r.mean_iwhub_utilization_pct, 2),
            "mean_fleet_utilization_pct": round(r.mean_fleet_utilization_pct, 2),
            "post_disruption_trans_fl": r.post_disruption_trans_fl,
            "post_disruption_trans_iw": r.post_disruption_trans_iw,
            "post_disruption_stack_fl": r.post_disruption_stack_fl,
            "post_disruption_stack_iw": r.post_disruption_stack_iw,
            "post_disruption_sort_iw": r.post_disruption_sort_iw,
            "post_disruption_sort_fl": r.post_disruption_sort_fl,
            "cumulative_trans_fl": r.cumulative_trans_fl,
            "cumulative_trans_iw": r.cumulative_trans_iw,
            "cumulative_stack_fl": r.cumulative_stack_fl,
            "cumulative_stack_iw": r.cumulative_stack_iw,
            "cumulative_sort_iw": r.cumulative_sort_iw,
            "cumulative_sort_fl": r.cumulative_sort_fl,
            "eligibility_violations": r.eligibility_violations,
            "serial_latency_penalized_makespan": round(r.serial_latency_penalized_makespan, 2),
            "solver_status": r.solver_status
        })

    json_out = os.path.join(output_dir, "scaled_ground_experiment_results.json")
    with open(json_out, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"  Saved structured experiment JSON: {json_out}\n")
    return results


if __name__ == "__main__":
    prob_path = os.path.join(
        os.path.dirname(__file__), "problems", "scaled_disruption_scenario.json"
    )
    run_scaled_experiment(prob_path)
