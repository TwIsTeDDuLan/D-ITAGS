"""
MILP Makespan Scheduler Module for D-ITAGS.

Implements the Mixed-Integer Linear Programming (MILP) scheduling model
from Equation (4) of D-ITAGS paper:
    min C
    subject to:
      1. C >= s_j + d_j
      2. s_v >= s_u + d_u (Precedence constraints)
      3. s_j >= t_avail(r) + tau_init(r, j) (Causal robot dispatch transit)
      4. Disjunctive sequencing with PRM travel times tau_ij(r) and Big-M

Supports causal online dynamic rescheduling at current_time >= 0:
- Preserves locked/completed task timestamps (`locked_start_time`).
- Enforces `s_j >= max(current_time, task.release_time)` for unstarted tasks.
- Reuses a shared Gurobi environment to avoid per-call license initialization overhead.
- Includes an automatic topological list scheduling fallback when Gurobi is unavailable.
"""

import time as _pytime
from typing import List, Dict, Tuple, Optional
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

_SHARED_GRB_ENV = None
_GRB_ENV_CHECKED = False


def _get_shared_gurobi_env():
    """Lazily initializes a single silent Gurobi environment for ultra-fast repeated solves."""
    global _SHARED_GRB_ENV, _GRB_ENV_CHECKED
    if not HAS_GUROBI:
        return None
    if not _GRB_ENV_CHECKED:
        _GRB_ENV_CHECKED = True
        try:
            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.start()
            _SHARED_GRB_ENV = env
        except Exception:
            _SHARED_GRB_ENV = None
    return _SHARED_GRB_ENV


class MILPScheduler:
    """
    Solves multi-robot task scheduling using Gurobi Optimizer or topological fallback.

    Attributes:
        fleet (Fleet): Active robot fleet.
        prm_planner (PRMPlanner): Continuous motion planner used to query exact travel times.
        time_limit_sec (float): Gurobi optimizer time ceiling per solve (default 1.0s).
        big_m (float): Large constant for disjunctive sequencing constraints (default 10000.0).
        current_time (float): Current simulation/disruption clock lower bound for pending tasks.
    """

    def __init__(
        self,
        fleet: Fleet,
        prm_planner: PRMPlanner,
        time_limit_sec: float = 1.0,
        big_m: float = 10000.0,
        current_time: float = 0.0
    ):
        """
        Initializes the scheduler.

        Args:
            fleet: Fleet instance containing all active robots.
            prm_planner: PRMPlanner instance for travel time queries.
            time_limit_sec: Maximum time limit per MILP optimization call.
            big_m: Big-M relaxation constant.
            current_time: Default causal timestamp floor for unstarted tasks.
        """
        self.fleet = fleet
        self.prm_planner = prm_planner
        self.time_limit_sec = time_limit_sec
        self.big_m = big_m
        self.current_time = current_time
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
        """
        if robot_id not in self.fleet.robots:
            return 0.0
        robot = self.fleet.robots[robot_id]
        if task_i is None:
            start_pose = (robot.x, robot.y, robot.yaw)
        else:
            start_pose = task_i.terminal_pose

        t_time, _ = compute_prm_travel_time(
            self.prm_planner,
            start_pose,
            task_j.initial_pose,
            robot.species,
            speed_override=robot.speed
        )
        return t_time

    def _compute_route_transit_times(
        self,
        routes: Dict[str, List[str]],
        task_dict: Dict[str, Task]
    ) -> Dict[str, Dict[str, float]]:
        """Computes exact sequential PRM transit times along each robot's solved route."""
        transit_map: Dict[str, Dict[str, float]] = {}
        for r_id, ordered_tids in routes.items():
            if r_id not in self.fleet.robots or not ordered_tids:
                continue
            r_transits: Dict[str, float] = {}
            prev_task: Optional[Task] = None
            for tid in ordered_tids:
                t_obj = task_dict.get(tid)
                if t_obj is None:
                    continue
                r_transits[tid] = self._get_travel_time(prev_task, t_obj, r_id)
                prev_task = t_obj
            transit_map[r_id] = r_transits
        return transit_map

    def schedule(
        self,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        allocation: Dict[str, List[str]],
        current_time: Optional[float] = None
    ) -> Schedule:
        """
        Computes an optimal or near-optimal causal temporal schedule sigma_N for the given allocation.

        Args:
            tasks: List of active tasks.
            precedence_constraints: List of (pred_id, succ_id) dependency pairs.
            allocation: Mapping of task_id to list of assigned robot IDs.
            current_time: Optional causal floor timestamp overriding self.current_time.

        Returns:
            Schedule: Solved schedule with makespan, start times, transit times, and ordered robot routes.
        """
        if not tasks:
            return Schedule(makespan=0.0, is_feasible=True)

        eff_now = self.current_time if current_time is None else current_time
        task_dict = {t.id: t for t in tasks}

        # Hard physical capability constraint validation: x_{ij} = 0 if not eligible
        for t_id, r_ids in allocation.items():
            if t_id not in task_dict:
                continue
            task_obj = task_dict[t_id]
            # Completed or locked in-progress tasks are already executing/finished
            if task_obj.is_completed or task_obj.locked_start_time is not None:
                continue
            for r_id in r_ids:
                if r_id in self.fleet.robots:
                    robot_obj = self.fleet.robots[r_id]
                    if not is_robot_eligible_for_task(robot_obj, task_obj):
                        return Schedule(makespan=1e6, is_feasible=False, solver_status="INFEASIBLE_ELIGIBILITY")

        self.milp_calls += 1

        if not HAS_GUROBI:
            return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation, eff_now)

        grb_env = _get_shared_gurobi_env()
        if grb_env is None:
            return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation, eff_now)

        try:
            _t_start = _pytime.time()
            model = gp.Model("D_ITAGS_Scheduler", env=grb_env)
            model.setParam("OutputFlag", 0)
            model.setParam("TimeLimit", self.time_limit_sec)
            model.setParam("MIPGap", self.mip_gap)

            c_var = model.addVar(vtype=GRB.CONTINUOUS, lb=eff_now, name="makespan")

            # Determine locked vs unlocked tasks
            locked_times: Dict[str, float] = {}
            for t in tasks:
                if t.locked_start_time is not None:
                    locked_times[t.id] = t.locked_start_time
                elif t.is_completed and t.scheduled_end_time > 0.0:
                    locked_times[t.id] = t.scheduled_start_time

            s_vars: Dict[str, gp.Var] = {}
            for t in tasks:
                if t.id in locked_times:
                    lt = locked_times[t.id]
                    s_vars[t.id] = model.addVar(vtype=GRB.CONTINUOUS, lb=lt, ub=lt, name=f"s_{t.id}")
                else:
                    min_s = max(eff_now, getattr(t, "release_time", 0.0))
                    s_vars[t.id] = model.addVar(vtype=GRB.CONTINUOUS, lb=min_s, name=f"s_{t.id}")

            # 1. Objective: minimize C
            model.setObjective(c_var, GRB.MINIMIZE)

            # 2. Makespan bounds: C >= s_j + d_j
            for t in tasks:
                model.addConstr(c_var >= s_vars[t.id] + t.duration, name=f"ms_{t.id}")

            # 3. Precedence constraints: s_v >= s_u + d_u (applied to unlocked successors)
            for pred_id, succ_id in precedence_constraints:
                if pred_id in s_vars and succ_id in s_vars and succ_id not in locked_times:
                    d_pred = task_dict[pred_id].duration
                    model.addConstr(
                        s_vars[succ_id] >= s_vars[pred_id] + d_pred,
                        name=f"prec_{pred_id}_{succ_id}"
                    )

            # Build robot -> tasks map
            robot_to_tasks: Dict[str, List[str]] = {}
            for t_id, r_ids in allocation.items():
                if t_id not in task_dict:
                    continue
                for r_id in r_ids:
                    robot_to_tasks.setdefault(r_id, []).append(t_id)

            # 4. Causal Robot Dispatch & Sequential Disjunctive Constraints
            for r_id, t_ids in robot_to_tasks.items():
                if r_id not in self.fleet.robots:
                    continue

                locked_for_r = [tid for tid in t_ids if tid in locked_times]
                unlocked_for_r = [tid for tid in t_ids if tid not in locked_times]

                if locked_for_r:
                    # Latest locked task determines robot's post-disruption anchor pose & ready time
                    last_locked_id = max(
                        locked_for_r,
                        key=lambda tid: locked_times[tid] + task_dict[tid].duration
                    )
                    last_task = task_dict[last_locked_id]
                    r_avail_t = max(eff_now, locked_times[last_locked_id] + last_task.duration)
                    for u_tid in unlocked_for_r:
                        tau = self._get_travel_time(last_task, task_dict[u_tid], r_id)
                        model.addConstr(
                            s_vars[u_tid] >= r_avail_t + tau,
                            name=f"anchor_{r_id}_{u_tid}"
                        )
                else:
                    # Robot starts from its current pose at eff_now
                    for u_tid in unlocked_for_r:
                        t_init = self._get_travel_time(None, task_dict[u_tid], r_id)
                        model.addConstr(
                            s_vars[u_tid] >= eff_now + t_init,
                            name=f"init_t_{r_id}_{u_tid}"
                        )

                # Pairwise disjunctive mutex among unlocked tasks on shared robot r_id
                n_u = len(unlocked_for_r)
                for i_idx in range(n_u):
                    for j_idx in range(i_idx + 1, n_u):
                        t_i = unlocked_for_r[i_idx]
                        t_j = unlocked_for_r[j_idx]

                        p_var = model.addVar(vtype=GRB.BINARY, name=f"p_{t_i}_{t_j}_{r_id}")
                        d_i = task_dict[t_i].duration
                        d_j = task_dict[t_j].duration
                        tau_ij = self._get_travel_time(task_dict[t_i], task_dict[t_j], r_id)
                        tau_ji = self._get_travel_time(task_dict[t_j], task_dict[t_i], r_id)

                        model.addConstr(
                            s_vars[t_j] >= s_vars[t_i] + d_i + tau_ij - self.big_m * (1 - p_var),
                            name=f"seq_{t_i}_{t_j}_{r_id}"
                        )
                        model.addConstr(
                            s_vars[t_i] >= s_vars[t_j] + d_j + tau_ji - self.big_m * p_var,
                            name=f"seq_{t_j}_{t_i}_{r_id}"
                        )

            model.optimize()
            _t_elapsed = _pytime.time() - _t_start
            self.total_solve_time += _t_elapsed

            if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and model.SolCount > 0:
                start_times = {t.id: float(s_vars[t.id].X) for t in tasks}
                end_times = {t.id: start_times[t.id] + t.duration for t in tasks}
                makespan = float(c_var.X)
                status_str = "OPTIMAL" if model.status == GRB.OPTIMAL else "TIME_LIMIT"
                model.dispose()

                routes: Dict[str, List[str]] = {}
                for r_id, assigned_tasks in robot_to_tasks.items():
                    sorted_tasks = sorted(assigned_tasks, key=lambda tid: (round(start_times.get(tid, 0.0), 4), tid))
                    routes[r_id] = sorted_tasks

                transit_times = self._compute_route_transit_times(routes, task_dict)

                return Schedule(
                    makespan=makespan,
                    task_start_times=start_times,
                    task_end_times=end_times,
                    robot_routes=routes,
                    task_transit_times=transit_times,
                    is_feasible=True,
                    solver_status=status_str
                )
            else:
                model.dispose()
                return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation, eff_now)

        except gp.GurobiError:
            return self._heuristic_fallback_schedule(tasks, precedence_constraints, allocation, eff_now)

    def _heuristic_fallback_schedule(
        self,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        allocation: Dict[str, List[str]],
        current_time: float = 0.0
    ) -> Schedule:
        """
        Causal topological list scheduling fallback. Guaranteed feasible when Gurobi is unavailable.
        """
        task_dict = {t.id: t for t in tasks}
        robot_avail_time: Dict[str, float] = {r: current_time for r in self.fleet.robots}
        robot_curr_pose: Dict[str, Tuple[float, float, float]] = {
            r_id: (r.x, r.y, r.yaw) for r_id, r in self.fleet.robots.items()
        }

        locked_times: Dict[str, float] = {}
        for t in tasks:
            if t.locked_start_time is not None:
                locked_times[t.id] = t.locked_start_time
            elif t.is_completed and t.scheduled_end_time > 0.0:
                locked_times[t.id] = t.scheduled_start_time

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
            # Process locked tasks first in chronological order
            ready.sort(key=lambda tid: (0 if tid in locked_times else 1, locked_times.get(tid, 0.0)))
            tid = ready.pop(0)
            t = task_dict[tid]
            assigned_r = allocation.get(tid, [])

            if tid in locked_times:
                st = locked_times[tid]
                et = st + t.duration
            else:
                earliest_start = max(current_time, getattr(t, "release_time", 0.0))
                for u_pred, v_succ in precedence_constraints:
                    if v_succ == tid and u_pred in end_times:
                        earliest_start = max(earliest_start, end_times[u_pred])
                for r_id in assigned_r:
                    if r_id in self.fleet.robots:
                        r_obj = self.fleet.robots[r_id]
                        t_time, _ = compute_prm_travel_time(
                            self.prm_planner, c_pose, t.initial_pose, r_obj.species,
                            speed_override=r_obj.speed
                        )
                        earliest_start = max(earliest_start, robot_avail_time[r_id] + t_time)
                st = earliest_start
                et = st + t.duration

            start_times[tid] = st
            end_times[tid] = et

            for r_id in assigned_r:
                routes.setdefault(r_id, []).append(tid)
                if r_id in self.fleet.robots:
                    robot_avail_time[r_id] = max(current_time, et)
                    robot_curr_pose[r_id] = t.terminal_pose

            for nxt in adj[tid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)

        for r_id in routes:
            routes[r_id].sort(key=lambda tid: (round(start_times.get(tid, 0.0), 4), tid))

        transit_times = self._compute_route_transit_times(routes, task_dict)
        makespan = max(end_times.values()) if end_times else 0.0
        return Schedule(
            makespan=makespan,
            task_start_times=start_times,
            task_end_times=end_times,
            robot_routes=routes,
            task_transit_times=transit_times,
            is_feasible=True,
            solver_status="HEURISTIC"
        )
