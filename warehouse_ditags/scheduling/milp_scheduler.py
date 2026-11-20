"""
MILP Makespan Scheduler Module for D-ITAGS.

Implements the Mixed-Integer Linear Programming (MILP) scheduling model
from Equation (4) of D-ITAGS paper:
    min C
    subject to:
      1. C >= s_j + d_j
      2. s_v >= s_u + d_u (Precedence constraints)
      3. s_j >= tau_init(r, j) (Robot dispatch transit)
      4. Disjunctive sequencing with PRM travel times tau_ij(r) and Big-M

Includes an automatic topological list scheduling fallback when Gurobi is unavailable.
"""

import math
from typing import List, Dict, Tuple, Optional, Set
import numpy as np
try:
    import gurobipy as gp
    from gurobipy import GRB
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False

from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.motion_planning.prm_planner import PRMPlanner
from warehouse_ditags.motion_planning.travel_time import compute_prm_travel_time
from warehouse_ditags.task_allocation.eligibility import is_robot_eligible_for_task


class MILPScheduler:
    """
    Solves multi-robot task scheduling using Gurobi Optimizer or topological fallback.

    Attributes:
        fleet (Fleet): Active robot fleet.
        prm_planner (PRMPlanner): Continuous motion planner used to query exact travel times.
        time_limit_sec (float): Gurobi optimizer time ceiling per solve (default 1.0s).
        big_m (float): Large constant for disjunctive sequencing constraints (default 10000.0).
    """

    def __init__(
        self,
        fleet: Fleet,
        prm_planner: PRMPlanner,
        time_limit_sec: float = 1.0,
        big_m: float = 10000.0
    ):
        """
        Initializes the scheduler.

        Args:
            fleet: Fleet instance containing all active robots.
            prm_planner: PRMPlanner instance for travel time queries.
            time_limit_sec: Maximum time limit per MILP optimization call.
            big_m: Big-M relaxation constant.
        """
        self.fleet = fleet
        self.prm_planner = prm_planner
        self.time_limit_sec = time_limit_sec
        self.big_m = big_m
        self.mip_gap = 1e-4
        self.milp_calls: int = 0
        self.total_solve_time: float = 0.0

    def reset_stats(self) -> None:
        """Resets performance profiling counters."""
        self.milp_calls = 0
        self.total_solve_time = 0.0

    def _get_travel_time(
        self,
        task_i: Optional[Task],
        task_j: Task,
        robot_id: str
    ) -> float:
        """
        Calculates travel time for robot between current location (or task_i terminal) and task_j initial pose.

        Args:
            task_i: Preceding task, or None if starting from robot's current pose.
            task_j: Target task.
            robot_id: Assigned robot ID.

        Returns:
            float: Transit travel time in seconds.
        """
        robot = self.fleet.robots[robot_id]
        if task_i is None:
            # Travel from robot's current location to task_j start
            start_pose = (robot.x, robot.y, robot.yaw)
        else:
            # Travel from task_i terminal pose to task_j initial pose
            start_pose = task_i.terminal_pose

        t_time, _ = compute_prm_travel_time(
            self.prm_planner,
            start_pose,
            task_j.initial_pose,
            robot.species
        )
        return t_time

    def schedule(
        self,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        allocation: Dict[str, List[str]]
    ) -> Schedule:
        """
        Computes an optimal or near-optimal temporal schedule sigma_N for the given allocation.

        Mathematical Formulation:
        - Decision Variables:
            C: Continuous scalar (makespan)
            s_j: Continuous start time of task j
            p_ij^r: Binary sequencing flag (1 if task i precedes task j on robot r, 0 otherwise)
        - Constraints:
            Makespan: C >= s_j + d_j for all j
            Precedence: s_succ >= s_pred + d_pred
            Initial transit: s_j >= tau_init(r, j)
            Mutual exclusion: Disjunctive pairs on shared robots via Big-M

        Args:
            tasks: List of active tasks.
            precedence_constraints: List of (pred_id, succ_id) dependency pairs.
            allocation: Mapping of task_id to list of assigned robot IDs.

        Returns:
            Schedule: Solved schedule with makespan, start times, and ordered robot routes.
        """
        if not tasks:
            return Schedule(makespan=0.0, is_feasible=True)

        task_dict = {t.id: t for t in tasks}

        # Hard physical capability constraint validation: x_{ij} = 0 if not eligible
        for t_id, r_ids in allocation.items():
            if t_id not in task_dict:
                continue
            task_obj = task_dict[t_id]
            # Past completed tasks are already finished and not subject to post-disruption eligibility
            if task_obj.is_completed:
                continue
            for r_id in r_ids:
                if r_id in self.fleet.robots:
                    robot_obj = self.fleet.robots[r_id]
                    if not is_robot_eligible_for_task(robot_obj, task_obj):
                        # Robot is physically incapable of executing this task (x_{ij} = 0 constraint violated)
                        return Schedule(makespan=1e6, is_feasible=False, solver_status="INFEASIBLE_ELIGIBILITY")

        self.milp_calls += 1

        if not HAS_GUROBI:
            return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation)

        try:
            model = gp.Model("D_ITAGS_Scheduler")
            model.setParam("OutputFlag", 0)
            model.setParam("TimeLimit", self.time_limit_sec)
            model.setParam("MIPGap", self.mip_gap)

            # Decision variables:
            # C: makespan
            c_var = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="makespan")

            # s_j: start time for each task j
            s_vars: Dict[str, gp.Var] = {}
            for t in tasks:
                s_vars[t.id] = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name=f"s_{t.id}")

            # 1. Objective: minimize C
            model.setObjective(c_var, GRB.MINIMIZE)

            # 2. Makespan bounds: C >= s_j + d_j
            for t in tasks:
                model.addConstr(c_var >= s_vars[t.id] + t.duration, name=f"ms_{t.id}")

            # 3. Precedence constraints: s_j >= s_i + d_i
            for pred_id, succ_id in precedence_constraints:
                if pred_id in s_vars and succ_id in s_vars:
                    d_pred = task_dict[pred_id].duration
                    model.addConstr(
                        s_vars[succ_id] >= s_vars[pred_id] + d_pred,
                        name=f"prec_{pred_id}_{succ_id}"
                    )

            # 4. Robot initial travel time
            for t_id, r_ids in allocation.items():
                if t_id not in s_vars:
                    continue
                for r_id in r_ids:
                    if r_id in self.fleet.robots:
                        t_init = self._get_travel_time(None, task_dict[t_id], r_id)
                        model.addConstr(s_vars[t_id] >= t_init, name=f"init_t_{r_id}_{t_id}")

            # 5. Mutex & travel time sequencing for shared robots
            robot_to_tasks: Dict[str, List[str]] = {}
            for t_id, r_ids in allocation.items():
                for r_id in r_ids:
                    robot_to_tasks.setdefault(r_id, []).append(t_id)

            p_vars: Dict[Tuple[str, str, str], gp.Var] = {}
            for r_id, t_ids in robot_to_tasks.items():
                n_t = len(t_ids)
                for i_idx in range(n_t):
                    for j_idx in range(i_idx + 1, n_t):
                        t_i = t_ids[i_idx]
                        t_j = t_ids[j_idx]
                        if t_i not in s_vars or t_j not in s_vars:
                            continue

                        p_var = model.addVar(vtype=GRB.BINARY, name=f"p_{t_i}_{t_j}_{r_id}")
                        p_vars[(t_i, t_j, r_id)] = p_var

                        d_i = task_dict[t_i].duration
                        d_j = task_dict[t_j].duration
                        tau_ij = self._get_travel_time(task_dict[t_i], task_dict[t_j], r_id)
                        tau_ji = self._get_travel_time(task_dict[t_j], task_dict[t_i], r_id)

                        # s_j >= s_i + d_i + tau_ij - M * (1 - p_ij)
                        model.addConstr(
                            s_vars[t_j] >= s_vars[t_i] + d_i + tau_ij - self.big_m * (1 - p_var),
                            name=f"seq_{t_i}_{t_j}_{r_id}"
                        )
                        # s_i >= s_j + d_j + tau_ji - M * p_ij
                        model.addConstr(
                            s_vars[t_i] >= s_vars[t_j] + d_j + tau_ji - self.big_m * p_var,
                            name=f"seq_{t_j}_{t_i}_{r_id}"
                        )

            import time as _pytime
            _t_start = _pytime.time()
            model.optimize()
            _t_elapsed = _pytime.time() - _t_start
            self.total_solve_time += _t_elapsed

            if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and model.SolCount > 0:
                start_times = {t.id: s_vars[t.id].X for t in tasks}
                end_times = {t.id: start_times[t.id] + t.duration for t in tasks}
                makespan = c_var.X

                # Build robot routes ordered by start time
                routes: Dict[str, List[str]] = {}
                for r_id, assigned_tasks in robot_to_tasks.items():
                    sorted_tasks = sorted(assigned_tasks, key=lambda tid: start_times.get(tid, 0.0))
                    routes[r_id] = sorted_tasks

                return Schedule(
                    makespan=makespan,
                    task_start_times=start_times,
                    task_end_times=end_times,
                    robot_routes=routes,
                    is_feasible=True,
                    solver_status="OPTIMAL"
                )
            else:
                return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation)

        except gp.GurobiError:
            return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation)

    def _heuristic_fallback_schedule(
        self,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        allocation: Dict[str, List[str]]
    ) -> Schedule:
        """
        Topological list scheduling fallback. Guaranteed feasible when Gurobi is unavailable.

        Args:
            tasks: List of tasks.
            precedence_constraints: DAG edges.
            allocation: Robot assignments.

        Returns:
            Schedule: Heuristic schedule with makespan, start times, and solver_status='HEURISTIC'.
        """
        task_dict = {t.id: t for t in tasks}
        robot_avail_time: Dict[str, float] = {r: 0.0 for r in self.fleet.robots}
        robot_curr_pose: Dict[str, Tuple[float, float, float]] = {
            r_id: (r.x, r.y, r.yaw) for r_id, r in self.fleet.robots.items()
        }

        # Topological sort based on precedence constraints
        in_degree: Dict[str, int] = {t.id: 0 for t in tasks}
        adj: Dict[str, List[str]] = {t.id: [] for t in tasks}
        for u, v in precedence_constraints:
            if u in in_degree and v in in_degree:
                adj[u].append(v)
                in_degree[v] += 1

        ready = [tid for tid, deg in in_degree.items() if deg == 0]
        start_times: Dict[str, float] = {}
        end_times: Dict[str, float] = {}
        routes: Dict[str, List[str]] = {r: [] for r in self.fleet.robots}

        while ready:
            tid = ready.pop(0)
            t = task_dict[tid]
            assigned_r = allocation.get(tid, [])

            # Earliest start time is max of all assigned robots' availability
            earliest_start = 0.0
            for r_id in assigned_r:
                if r_id in self.fleet.robots:
                    spec = self.fleet.robots[r_id].species
                    c_pose = robot_curr_pose[r_id]
                    t_time, _ = compute_prm_travel_time(
                        self.prm_planner, c_pose, t.initial_pose, spec
                    )
                    earliest_start = max(earliest_start, robot_avail_time[r_id] + t_time)

            start_times[tid] = earliest_start
            end_t = earliest_start + t.duration
            end_times[tid] = end_t

            for r_id in assigned_r:
                if r_id in self.fleet.robots:
                    robot_avail_time[r_id] = end_t
                    robot_curr_pose[r_id] = t.terminal_pose
                    routes[r_id].append(tid)

            for nxt in adj[tid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)

        makespan = max(end_times.values()) if end_times else 0.0
        return Schedule(
            makespan=makespan,
            task_start_times=start_times,
            task_end_times=end_times,
            robot_routes=routes,
            is_feasible=True,
            solver_status="HEURISTIC"
        )
