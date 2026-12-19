"""
Targeted Repair & Bottleneck-Aware Adaptive Role Reallocation Module for D-ITAGS.

Implements:
1. Native incremental targeted repair procedures from D-ITAGS Section V (Fig. 2):
   - `TASK_DELAY`: Re-schedules active tasks via MILP without modifying robot coalitions.
   - `AGENT_FAILURE`: Strips the disabled robot from incomplete tasks, constructs a partial
     AllocationNode, and performs warm-started GBFS search.
   - `AGENT_DEGRADED`: Updates per-robot kinematic velocity multiplier and recalculates schedule.
   - `INCREASED_TRAITS`: Expands coalitions if new payload/supervision requirements exceed capacity.
   - `TASK_ABORTED`: Drops cancelled tasks and re-solves remaining temporal schedule.
   - `NEW_AGENT`: Tests whether integrating newly available robots improves system makespan.

2. Bottleneck-Aware Adaptive Role Reallocation (`adaptive_role_reallocation`):
   - Evaluates stage-wise exclusive workload pressure across surviving capabilities
     (e.g., Forklift-exclusive vertical stacking vs iw.hub-exclusive narrow-aisle sorting).
   - Computes the analytical load-equalizing cross-role offload ratio p_IW* in [0, 1] and
     selectively shifts pending flexible transport tasks off scarce surviving forklifts onto
     surplus iw.hub AMRs while preserving unaffected assignments and causal schedule continuity.
"""

import copy
import math
from typing import List, Dict, Tuple, Optional, Any
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.robots.robot import RobotState
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.greedy_best_first import GreedyBestFirstSearch
from warehouse_ditags.task_allocation.heuristics import compute_apr, compute_nsq, compute_tetaq
from warehouse_ditags.scheduling.bounds import compute_makespan_bounds


class TargetedRepairModule:
    """
    Executes localized graph repair and bottleneck-aware adaptive role reallocation
    on existing allocations upon environmental disruptions.

    Attributes:
        fleet (Fleet): Robot fleet manager.
        gbfs (GreedyBestFirstSearch): GBFS engine used for warm-started repairs.
        scheduler (MILPScheduler): Fast causal temporal scheduler.
    """

    def __init__(
        self,
        fleet: Fleet,
        gbfs: GreedyBestFirstSearch
    ):
        self.fleet = fleet
        self.gbfs = gbfs
        self.scheduler = gbfs.scheduler

    def handle_event(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """
        Dispatches targeted repair according to the disruption's EventType.
        """
        if current_node is None:
            res = self.gbfs.search(tasks, precedence_constraints)
            return res if res is not None else AllocationNode()

        if event.event_type == EventType.TASK_DELAY:
            return self._repair_task_delay(event, tasks, precedence_constraints, current_node)

        elif event.event_type == EventType.AGENT_FAILURE:
            return self._repair_agent_failure(event, tasks, precedence_constraints, current_node)

        elif event.event_type == EventType.AGENT_DEGRADED:
            return self._repair_agent_degraded(event, tasks, precedence_constraints, current_node)

        elif event.event_type == EventType.INCREASED_TRAITS:
            return self._repair_increased_traits(event, tasks, precedence_constraints, current_node)

        elif event.event_type == EventType.TASK_ABORTED:
            return self._repair_task_aborted(event, tasks, precedence_constraints, current_node)

        elif event.event_type == EventType.NEW_AGENT:
            return self._repair_new_agent(event, tasks, precedence_constraints, current_node)

        return current_node

    def _repair_task_delay(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """Increases duration of delayed task and executes fast MILP re-scheduling without modifying assignments."""
        delay = event.details.get("delay_seconds", 5.0)
        task_id = event.task_id

        for t in tasks:
            if t.id == task_id and not t.is_completed:
                t.duration += delay
                break

        new_sched = self.scheduler.schedule(tasks, precedence_constraints, current_node.assignment)
        c_lb, c_ub = compute_makespan_bounds(tasks)
        apr = compute_apr(tasks, current_node.assignment, self.fleet)
        nsq = compute_nsq(new_sched.makespan, c_lb, c_ub)
        tetaq = compute_tetaq(apr, nsq, self.gbfs.alpha)

        return AllocationNode(
            assignment=copy.deepcopy(current_node.assignment),
            schedule=new_sched,
            apr=apr,
            nsq=nsq,
            tetaq=tetaq,
            depth=current_node.depth
        )

    def _relax_aerial_traits_if_no_drones(self, tasks: List[Task]) -> None:
        """
        Graceful degradation safeguard: if ALL aerial drones are simultaneously offline or charging,
        relaxes optional aerial supervisory traits on incomplete ground tasks so ground logistics do not deadlock.
        """
        operational_drones = [
            r for r in self.fleet.get_robots_by_species("drone")
            if r.state not in (RobotState.FAILED, RobotState.LOW_BATTERY, RobotState.CHARGING)
        ]
        if operational_drones:
            return
        for t in tasks:
            if not t.is_completed and t.locked_start_time is None and len(t.desired_traits) >= 8:
                # Only relax supervisory traits on ground tasks (heavy_transport, stacking, or sorting)
                if t.desired_traits[4] > 0.5 or t.desired_traits[5] > 0.5 or t.desired_traits[6] > 0.5:
                    t.desired_traits[0] = 0.0
                    t.desired_traits[2] = 0.0
                    t.desired_traits[7] = 0.0

    def _repair_agent_failure(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """
        Removes failed robot from incomplete tasks and executes warm-started GBFS.
        Preserves unaffected robot assignments according to D-ITAGS Section V.
        """
        failed_robot_id = event.robot_id
        new_assignment = copy.deepcopy(current_node.assignment)

        # Mark robot state according to failure cause
        reason = str(event.details.get("reason", "")).lower()
        if failed_robot_id in self.fleet.robots:
            r_obj = self.fleet.robots[failed_robot_id]
            if "battery" in reason or (r_obj.is_aerial and r_obj.drone_battery and r_obj.drone_battery.needs_charge()):
                r_obj.state = RobotState.LOW_BATTERY
            else:
                r_obj.state = RobotState.FAILED
                r_obj.current_path = []
                r_obj.path_index = 0
            r_obj.current_task_id = None

        # Strip failed robot from all incomplete tasks (and unlock if interrupted mid-task)
        for t in tasks:
            if not t.is_completed and t.id in new_assignment:
                if failed_robot_id in new_assignment[t.id]:
                    new_assignment[t.id].remove(failed_robot_id)
                    t.is_in_progress = False
                    t.locked_start_time = None

        self._relax_aerial_traits_if_no_drones(tasks)

        partial_sched = self.scheduler.schedule(tasks, precedence_constraints, new_assignment)
        c_lb, c_ub = compute_makespan_bounds(tasks)
        partial_apr = compute_apr(tasks, new_assignment, self.fleet)
        partial_nsq = compute_nsq(partial_sched.makespan, c_lb, c_ub)
        partial_tetaq = compute_tetaq(partial_apr, partial_nsq, self.gbfs.alpha)

        partial_node = AllocationNode(
            assignment=new_assignment,
            schedule=partial_sched,
            apr=partial_apr,
            nsq=partial_nsq,
            tetaq=partial_tetaq,
            depth=current_node.depth + 1
        )

        repaired_node = self.gbfs.search(tasks, precedence_constraints, initial_node=partial_node)
        return repaired_node if repaired_node is not None else partial_node

    def _repair_agent_degraded(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """Reduces velocity multiplier of the specific degraded robot and re-solves temporal schedule."""
        degraded_robot_id = event.robot_id
        speed_factor = float(event.details.get("speed_factor", 0.5))

        if degraded_robot_id in self.fleet.robots:
            self.fleet.robots[degraded_robot_id].speed_multiplier *= speed_factor

        new_sched = self.scheduler.schedule(tasks, precedence_constraints, current_node.assignment)
        c_lb, c_ub = compute_makespan_bounds(tasks)
        apr = compute_apr(tasks, current_node.assignment, self.fleet)
        nsq = compute_nsq(new_sched.makespan, c_lb, c_ub)
        tetaq = compute_tetaq(apr, nsq, self.gbfs.alpha)

        return AllocationNode(
            assignment=copy.deepcopy(current_node.assignment),
            schedule=new_sched,
            apr=apr,
            nsq=nsq,
            tetaq=tetaq,
            depth=current_node.depth
        )

    def _repair_increased_traits(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """Updates task trait requirement vector and performs incremental GBFS if current coalition is insufficient."""
        task_id = event.task_id
        new_desired = event.details.get("new_desired_traits")

        for t in tasks:
            if t.id == task_id and new_desired is not None and not t.is_completed:
                t.desired_traits = list(new_desired)
                break

        self._relax_aerial_traits_if_no_drones(tasks)

        partial_assignment = copy.deepcopy(current_node.assignment)
        c_lb, c_ub = compute_makespan_bounds(tasks)
        partial_apr = compute_apr(tasks, partial_assignment, self.fleet)

        if partial_apr <= 1e-6:
            return current_node

        partial_sched = self.scheduler.schedule(tasks, precedence_constraints, partial_assignment)
        partial_nsq = compute_nsq(partial_sched.makespan, c_lb, c_ub)
        partial_tetaq = compute_tetaq(partial_apr, partial_nsq, self.gbfs.alpha)

        partial_node = AllocationNode(
            assignment=partial_assignment,
            schedule=partial_sched,
            apr=partial_apr,
            nsq=partial_nsq,
            tetaq=partial_tetaq,
            depth=current_node.depth + 1
        )

        repaired_node = self.gbfs.search(tasks, precedence_constraints, initial_node=partial_node)
        return repaired_node if repaired_node is not None else partial_node

    def _repair_task_aborted(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """Prunes cancelled task and re-schedules active operations."""
        task_id = event.task_id
        remaining_tasks = [t for t in tasks if t.id != task_id]
        remaining_precedence = [(u, v) for u, v in precedence_constraints if u != task_id and v != task_id]

        new_assignment = {k: v for k, v in current_node.assignment.items() if k != task_id}
        new_sched = self.scheduler.schedule(remaining_tasks, remaining_precedence, new_assignment)

        c_lb, c_ub = compute_makespan_bounds(remaining_tasks)
        apr = compute_apr(remaining_tasks, new_assignment, self.fleet)
        nsq = compute_nsq(new_sched.makespan, c_lb, c_ub)
        tetaq = compute_tetaq(apr, nsq, self.gbfs.alpha)

        return AllocationNode(
            assignment=new_assignment,
            schedule=new_sched,
            apr=apr,
            nsq=nsq,
            tetaq=tetaq,
            depth=current_node.depth
        )

    def _repair_new_agent(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """Evaluates whether integrating a newly available agent lowers total makespan without disrupting locked tasks."""
        locked_seed: Dict[str, List[str]] = {}
        for t in tasks:
            if t.is_completed or t.locked_start_time is not None or t.is_in_progress:
                locked_seed[t.id] = copy.deepcopy(current_node.assignment.get(t.id, []))
            else:
                locked_seed[t.id] = []

        c_lb, c_ub = compute_makespan_bounds(tasks)
        seed_sched = self.scheduler.schedule(tasks, precedence_constraints, locked_seed)
        seed_apr = compute_apr(tasks, locked_seed, self.fleet)
        seed_nsq = compute_nsq(seed_sched.makespan, c_lb, c_ub)
        seed_node = AllocationNode(
            assignment=locked_seed,
            schedule=seed_sched,
            apr=seed_apr,
            nsq=seed_nsq,
            tetaq=compute_tetaq(seed_apr, seed_nsq, self.gbfs.alpha),
            depth=0
        )

        candidate = self.gbfs.search(tasks, precedence_constraints, initial_node=seed_node)
        if (
            candidate and candidate.schedule and current_node.schedule and
            candidate.schedule.makespan < current_node.schedule.makespan - 0.5
        ):
            return candidate
        return current_node

    def analyze_bottleneck_and_role_shift(
        self,
        tasks: List[Task],
        disruption_time: float = 0.0
    ) -> Dict[str, Any]:
        """
        Computes stage-wise capability bottleneck pressures and the closed-form
        load-equalizing cross-role transport share p_IW* in [0, 1] for iw.hub AMRs.

        Mathematical Derivation:
            Let W_trans, W_stack, W_sort be remaining unfinished durations per stage,
            and N_FL, N_IW be operational Forklift and iw.hub counts.
            Assigning x in [0, W_trans] seconds of transport to iw.hubs yields:
                L_FL(x) = (W_stack + W_trans - x) / N_FL
                L_IW(x) = (W_sort + x) / N_IW
            Equalizing L_FL(x*) = L_IW(x*) gives:
                x* = clamp((N_IW * (W_stack + W_trans) - N_FL * W_sort) / (N_FL + N_IW), 0, W_trans)
                p_IW* = x* / W_trans
        """
        op_fl = [
            r for r in self.fleet.get_robots_by_species("forklift")
            if r.state not in (RobotState.FAILED, RobotState.LOW_BATTERY, RobotState.CHARGING)
        ]
        op_iw = [
            r for r in self.fleet.get_robots_by_species("iwhub")
            if r.state not in (RobotState.FAILED, RobotState.LOW_BATTERY, RobotState.CHARGING)
        ]
        n_fl = len(op_fl)
        n_iw = len(op_iw)

        w_trans = 0.0
        w_stack = 0.0
        w_sort = 0.0
        unstarted_trans_ids: List[str] = []

        for t in tasks:
            if t.is_completed:
                continue
            rem_dur = t.duration
            if t.locked_start_time is not None:
                rem_dur = max(0.0, (t.locked_start_time + t.duration) - disruption_time)

            ttype = t.task_type.lower()
            if ttype == "transport":
                w_trans += rem_dur
                if t.locked_start_time is None and not t.is_in_progress:
                    unstarted_trans_ids.append(t.id)
            elif ttype == "stacking":
                w_stack += rem_dur
            elif ttype == "sorting":
                w_sort += rem_dur

        beta_fl_excl = w_stack / max(n_fl, 1)
        beta_iw_excl = w_sort / max(n_iw, 1)
        imbalance_sec = beta_fl_excl - beta_iw_excl

        if (n_fl + n_iw) > 0 and w_trans > 1e-6:
            raw_x = (n_iw * (w_stack + w_trans) - n_fl * w_sort) / float(n_fl + n_iw)
            x_star = max(0.0, min(w_trans, raw_x))
            p_iw_star = x_star / w_trans
        else:
            x_star = 0.0
            p_iw_star = 0.0

        # Trigger broader role reallocation when forklift stacking bottleneck exceeds iw.hub load
        trigger_reallocation = (imbalance_sec > 5.0 or p_iw_star > 0.35) and len(unstarted_trans_ids) > 0

        return {
            "n_fl": n_fl,
            "n_iw": n_iw,
            "w_trans": w_trans,
            "w_stack": w_stack,
            "w_sort": w_sort,
            "beta_fl_excl": beta_fl_excl,
            "beta_iw_excl": beta_iw_excl,
            "imbalance_sec": imbalance_sec,
            "optimal_iw_transport_share": p_iw_star,
            "unstarted_transport_count": len(unstarted_trans_ids),
            "trigger_reallocation": trigger_reallocation,
        }

    def adaptive_role_reallocation(
        self,
        failed_robot_ids: List[str],
        disruption_time: float,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> Tuple[AllocationNode, Dict[str, Any]]:
        """
        Executes Bottleneck-Aware Adaptive Role Reallocation & Schedule Restructuring:
        1. Marks failed robots offline and strips them from incomplete tasks.
        2. Evaluates bottleneck pressures (beta_FL vs beta_IW) and optimal offload ratio p_IW*.
        3. If forklift bottleneck pressure warrants role shift:
           - Offloads up to ceil(p_IW* * |T_trans_unstarted|) unstarted transport tasks onto iw.hub AMRs,
             freeing scarce surviving forklifts exclusively for critical-path vertical stacking.
           - Re-balances unstarted stacking tasks across surviving forklifts to prevent queue pileups.
           - Preserves unaffected sorting assignments on iw.hubs to minimize unnecessary schedule churn.
        4. Warm-starts GBFS + causal MILP to finalize coalition assignments and optimal start times.
        """
        new_assignment = copy.deepcopy(current_node.assignment) if current_node else {t.id: [] for t in tasks}
        failed_set = set(failed_robot_ids)

        for rid in failed_robot_ids:
            if rid in self.fleet.robots:
                r_obj = self.fleet.robots[rid]
                r_obj.state = RobotState.FAILED
                r_obj.current_task_id = None
                r_obj.current_path = []

        # 1. Strip failed robots from incomplete tasks
        for t in tasks:
            if not t.is_completed and t.id in new_assignment:
                before_len = len(new_assignment[t.id])
                new_assignment[t.id] = [r for r in new_assignment[t.id] if r not in failed_set]
                if len(new_assignment[t.id]) < before_len:
                    t.is_in_progress = False
                    t.locked_start_time = None

        self._relax_aerial_traits_if_no_drones(tasks)

        # 2. Compute bottleneck diagnostics and optimal iw.hub transport share
        diag = self.analyze_bottleneck_and_role_shift(tasks, disruption_time=disruption_time)
        p_iw = diag["optimal_iw_transport_share"]

        unstarted_trans = [
            t for t in tasks
            if not t.is_completed and t.locked_start_time is None and not t.is_in_progress
            and t.task_type.lower() == "transport"
        ]
        target_iw_trans_count = int(round(p_iw * len(unstarted_trans)))
        if p_iw > 0.85:
            target_iw_trans_count = len(unstarted_trans)

        if diag["trigger_reallocation"] and target_iw_trans_count > 0:
            # Count how many unstarted transport tasks are already on operational iw.hubs
            already_iw = 0
            fl_held_trans: List[Task] = []
            unassigned_trans: List[Task] = []

            for t in unstarted_trans:
                assigned = new_assignment.get(t.id, [])
                has_iw = any(
                    r in self.fleet.robots and self.fleet.robots[r].species_name == "iwhub"
                    for r in assigned
                )
                has_fl = any(
                    r in self.fleet.robots and self.fleet.robots[r].species_name == "forklift"
                    for r in assigned
                )
                if has_iw:
                    already_iw += 1
                elif has_fl:
                    fl_held_trans.append(t)
                else:
                    unassigned_trans.append(t)

            # First route unassigned (stripped) transport tasks to iw.hubs, then offload from surviving forklifts
            need_shift = max(0, target_iw_trans_count - already_iw)
            candidates_to_shift = unassigned_trans + fl_held_trans
            shifted_ids = set()

            for t in candidates_to_shift[:need_shift]:
                # Keep any assigned aerial drone, strip ground forklift, steer desired_traits to iw.hub capability
                new_assignment[t.id] = [
                    r for r in new_assignment.get(t.id, [])
                    if r in self.fleet.robots and self.fleet.robots[r].is_aerial
                ]
                if len(t.desired_traits) >= 8 and diag["n_iw"] > 0:
                    t.desired_traits = list(t.desired_traits)
                    t.desired_traits[4] = 1.0
                    t.desired_traits[6] = 1.0  # Directs GBFS to flexible narrow-capable iw.hub AMRs
                shifted_ids.add(t.id)

            # Re-balance unstarted stacking tasks across all surviving forklifts if bottleneck is severe
            if diag["imbalance_sec"] > 10.0 and diag["n_fl"] > 0:
                for t in tasks:
                    if (
                        not t.is_completed and t.locked_start_time is None and not t.is_in_progress
                        and t.task_type.lower() == "stacking"
                    ):
                        # Clear ground forklift assignment so GBFS load-balances stacking evenly across surviving FLs
                        new_assignment[t.id] = [
                            r for r in new_assignment.get(t.id, [])
                            if r in self.fleet.robots and self.fleet.robots[r].is_aerial
                        ]

            diag["offloaded_transport_tasks"] = len(shifted_ids)
        else:
            diag["offloaded_transport_tasks"] = 0

        # 3. Build warm-started partial node and execute GBFS + causal MILP schedule
        prev_time = self.scheduler.current_time
        self.scheduler.current_time = max(prev_time, disruption_time)
        try:
            partial_sched = self.scheduler.schedule(tasks, precedence_constraints, new_assignment)
            c_lb, c_ub = compute_makespan_bounds(tasks)
            partial_apr = compute_apr(tasks, new_assignment, self.fleet)
            partial_nsq = compute_nsq(partial_sched.makespan, c_lb, c_ub)
            partial_tetaq = compute_tetaq(partial_apr, partial_nsq, self.gbfs.alpha)

            partial_node = AllocationNode(
                assignment=new_assignment,
                schedule=partial_sched,
                apr=partial_apr,
                nsq=partial_nsq,
                tetaq=partial_tetaq,
                depth=(current_node.depth + 1) if current_node else 0
            )

            repaired_node = self.gbfs.search(tasks, precedence_constraints, initial_node=partial_node)
            final_node = repaired_node if repaired_node is not None else partial_node
        finally:
            self.scheduler.current_time = prev_time

        return final_node, diag
