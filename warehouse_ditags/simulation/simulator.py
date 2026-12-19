"""
Warehouse Simulation Engine & System Coordinator for D-ITAGS.

Central orchestrator linking:
1. Environment: `WarehouseMap`, `Zone`, `StagingSlot`, and `Pallet` entities.
2. Heterogeneous Fleet: Drones, Forklifts, and iw.hub AMRs.
3. Motion Planning: `PRMPlanner` with continuous SE(2) collision checking.
4. Scheduling: Causal `MILPScheduler` (Gurobi optimizer + topological fallback).
5. Task Allocation: `GreedyBestFirstSearch` on the allocation graph.
6. Targeted Repair & Role Reallocation: `TargetedRepairModule` for fast online adaptation.
7. Cargo Inflow: `PalletArrivalStream` generating 3-phase coalition logistics missions
   (Transport -> Vertical Stacking -> Narrow-Aisle Sorting).
"""

import copy
import math
import time
from typing import List, Dict, Tuple, Optional, Any
from warehouse_ditags.environment.warehouse_map import WarehouseMap
from warehouse_ditags.environment.pallet import Pallet, PalletColor, PalletState, StagingSlot
from warehouse_ditags.robots.fleet import Fleet, create_default_fleet
from warehouse_ditags.robots.robot import Robot, RobotState
from warehouse_ditags.motion_planning.prm_planner import PRMPlanner
from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.scheduling.bounds import compute_makespan_bounds
from warehouse_ditags.scheduling.milp_scheduler import MILPScheduler
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.greedy_best_first import GreedyBestFirstSearch
from warehouse_ditags.task_allocation.heuristics import compute_apr, compute_nsq, compute_tetaq
from warehouse_ditags.targeted_repair.repair_module import TargetedRepairModule
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.simulation.pallet_stream import PalletArrivalStream
from warehouse_ditags.simulation.event_generator import EventGenerator


class WarehouseSimulator:
    """
    Real-time continuous D-ITAGS multi-robot warehouse simulation coordinator.
    """

    def __init__(
        self,
        map_width: float = 60.0,
        map_height: float = 50.0,
        fleet: Optional[Fleet] = None,
        alpha: float = 0.3,
        use_aerial_supervision: bool = True,
        enable_dynamic_arrivals: bool = True,
        enable_stochastic_events: bool = True
    ):
        self.warehouse_map = WarehouseMap(width=map_width, height=map_height)
        self.fleet = fleet or create_default_fleet()
        self.prm_planner = PRMPlanner(self.warehouse_map)
        self.scheduler = MILPScheduler(self.fleet, self.prm_planner)
        self.gbfs = GreedyBestFirstSearch(self.fleet, self.scheduler, alpha=alpha)
        self.repair_module = TargetedRepairModule(self.fleet, self.gbfs)
        self.pallet_stream = PalletArrivalStream()
        self.event_generator = EventGenerator(
            self.fleet,
            enable_stochastic_events=enable_stochastic_events
        )

        self.use_aerial_supervision = use_aerial_supervision
        self.enable_dynamic_arrivals = enable_dynamic_arrivals

        self.tasks: List[Task] = []
        self.precedence_constraints: List[Tuple[str, str]] = []
        self.current_allocation_node: Optional[AllocationNode] = None
        self.pallets: List[Pallet] = []

        self.sim_time: float = 0.0
        self.recent_events: List[RepairEvent] = []
        self.completed_tasks_count: int = 0
        self.repair_count: int = 0
        self.last_repair_latency_ms: float = 0.0
        self.last_bottleneck_diag: Dict[str, Any] = {}
        self.telemetry_history: List[Dict[str, Any]] = []

        self._pallet_cursor: int = 0
        self._robot_nav_phase: Dict[str, str] = {}
        self._task_exec_elapsed: Dict[str, float] = {}
        self._last_telemetry_sample: float = -1.0

    def add_task(self, task: Task) -> None:
        """Enqueues a task into the simulation."""
        self.tasks.append(task)

    def add_precedence(self, pred_id: str, succ_id: str) -> None:
        """Adds a precedence constraint requiring pred_id to finish before succ_id starts."""
        self.precedence_constraints.append((pred_id, succ_id))

    def solve_initial_allocation(self) -> None:
        """
        Executes initial GBFS combinatorial search to compute optimal coalition allocations
        and temporal schedule for all registered tasks.
        """
        if self.tasks:
            self.scheduler.current_time = self.sim_time
            t0 = time.time()
            self.current_allocation_node = self.gbfs.search(self.tasks, self.precedence_constraints)
            self.last_repair_latency_ms = (time.time() - t0) * 1000.0
            self._sync_task_metadata_from_node()
            self._dispatch_robot_routes()
            self._sample_telemetry(force=True)

    def _sync_task_metadata_from_node(self) -> None:
        """Synchronizes solved robot assignments and scheduled timestamps onto Task objects."""
        if not self.current_allocation_node:
            return
        assign = self.current_allocation_node.assignment
        sched = self.current_allocation_node.schedule
        for t in self.tasks:
            t.assigned_robots = list(assign.get(t.id, []))
            if sched:
                t.scheduled_start_time = sched.task_start_times.get(t.id, t.scheduled_start_time)
                t.scheduled_end_time = sched.task_end_times.get(t.id, t.scheduled_end_time)

        # Clean up stale navigation phases for robots whose active task was reassigned away
        task_dict = {t.id: t for t in self.tasks}
        for r_id, robot in self.fleet.robots.items():
            if robot.state in (RobotState.FAILED, RobotState.CHARGING, RobotState.LOW_BATTERY):
                self._robot_nav_phase.pop(r_id, None)
                continue
            if robot.current_task_id:
                t_cur = task_dict.get(robot.current_task_id)
                if t_cur is None or t_cur.is_completed or r_id not in assign.get(robot.current_task_id, []):
                    robot.current_task_id = None
                    robot.partner_robot_id = None
                    robot.current_path = []
                    robot.path_index = 0
                    robot.state = RobotState.IDLE
                    self._robot_nav_phase.pop(r_id, None)

    def _are_predecessors_completed(self, task_id: str, task_dict: Dict[str, Task]) -> bool:
        """Returns True if every precedence predecessor of task_id is completed."""
        for pred_id, succ_id in self.precedence_constraints:
            if succ_id == task_id:
                pred_task = task_dict.get(pred_id)
                if pred_task and not pred_task.is_completed:
                    return False
        return True

    def _dispatch_robot_routes(self) -> None:
        """
        Atomically dispatches predecessor-ready tasks to idle operational robot coalitions
        ordered by scheduled start time. Prevents head-of-line blocking and coalition deadlocks.
        """
        if not self.current_allocation_node or not self.current_allocation_node.schedule:
            return

        sched = self.current_allocation_node.schedule
        assign = self.current_allocation_node.assignment
        task_dict = {t.id: t for t in self.tasks}

        ready_tasks = [
            t for t in self.tasks
            if not t.is_completed
            and not t.is_in_progress
            and self._are_predecessors_completed(t.id, task_dict)
        ]
        ready_tasks.sort(key=lambda t: (sched.task_start_times.get(t.id, 0.0), t.id))

        for task in ready_tasks:
            op_rids = [
                rid for rid in assign.get(task.id, [])
                if rid in self.fleet.robots and self.fleet.robots[rid].is_operational
            ]
            if not op_rids:
                continue

            # Atomic coalition reservation: all partners must be either already assigned to this task or IDLE
            can_claim = all(
                (self.fleet.robots[rid].current_task_id == task.id)
                or (self.fleet.robots[rid].state == RobotState.IDLE and self.fleet.robots[rid].current_task_id is None)
                for rid in op_rids
            )
            if not can_claim:
                continue

            for r_id in op_rids:
                robot = self.fleet.robots[r_id]
                if robot.current_task_id == task.id:
                    continue
                gx, gy = task.initial_pose[0], task.initial_pose[1]
                if robot.is_aerial:
                    gx = min(self.warehouse_map.width - 2.0, gx + 0.5)
                    gy = min(self.warehouse_map.height - 2.0, gy + 0.5)

                path, _ = self.prm_planner.plan_path(
                    robot.x, robot.y,
                    gx, gy,
                    is_aerial=robot.is_aerial,
                    narrow_capable=(robot.species.traits[6] > 0.5)
                )
                robot.set_path(path)
                robot.current_task_id = task.id
                self._robot_nav_phase[r_id] = "to_start" if path and len(path) > 1 else "ready_at_start"
                if self._robot_nav_phase[r_id] == "ready_at_start":
                    robot.current_path = []

    def step(self, dt: float) -> None:
        """
        Advances the continuous SE(2) warehouse simulation forward by dt seconds.
        """
        self.sim_time += dt
        self.scheduler.current_time = self.sim_time

        # 1. Dynamic inbound pallet stream (bounded active backlog so simulation stays responsive)
        active_unfinished = sum(1 for t in self.tasks if not t.is_completed)
        if self.enable_dynamic_arrivals and active_unfinished < 24:
            new_pallet = self.pallet_stream.step(dt)
            if new_pallet is not None:
                self.pallets.append(new_pallet)
                self._create_tasks_for_pallet(new_pallet)

        task_dict = {t.id: t for t in self.tasks}
        pallet_dict = {p.id: p for p in self.pallets}

        # 2. Step kinematic robot trajectories
        for r_id, robot in self.fleet.robots.items():
            reached_dest = robot.step_motion(dt)
            phase = self._robot_nav_phase.get(r_id)

            if phase == "to_start" and reached_dest:
                self._robot_nav_phase[r_id] = "ready_at_start"
            elif phase == "executing" and reached_dest:
                self._robot_nav_phase[r_id] = "done_exec_path"
            elif phase == "to_charger" and reached_dest:
                self._robot_nav_phase[r_id] = "charging_docked"
                robot.state = RobotState.CHARGING

            # Continuously synchronize carried pallet pose with ground carrier robot
            if robot.carrying_pallet_id and robot.carrying_pallet_id in pallet_dict:
                p_obj = pallet_dict[robot.carrying_pallet_id]
                p_obj.current_x = robot.x
                p_obj.current_y = robot.y
                p_obj.current_yaw = robot.yaw

        # 3. Synchronize multi-robot coalitions & advance in-progress task execution
        assign_map = self.current_allocation_node.assignment if self.current_allocation_node else {}
        for task in self.tasks:
            if task.is_completed:
                continue

            assigned_rids = [
                rid for rid in assign_map.get(task.id, [])
                if rid in self.fleet.robots and self.fleet.robots[rid].is_operational
            ]
            if not assigned_rids:
                continue

            if not task.is_in_progress:
                # Start execution once predecessors are complete and all coalition partners reached initial_pose
                if not self._are_predecessors_completed(task.id, task_dict):
                    continue
                all_ready = all(
                    self.fleet.robots[rid].current_task_id == task.id
                    and self._robot_nav_phase.get(rid) in ("ready_at_start", "executing", "done_exec_path")
                    for rid in assigned_rids
                )
                if all_ready:
                    self._start_task_execution(task, assigned_rids, pallet_dict)

            if task.is_in_progress:
                self._task_exec_elapsed[task.id] = self._task_exec_elapsed.get(task.id, 0.0) + dt
                all_arrived_terminal = all(
                    self._robot_nav_phase.get(rid) == "done_exec_path"
                    for rid in assigned_rids
                )
                # Manipulation dwell time (e.g. hydraulic mast lift or rack placement)
                min_dwell = 2.5 if task.task_type == "stacking" else 1.2
                if all_arrived_terminal and self._task_exec_elapsed[task.id] >= min_dwell:
                    self._complete_task_execution(task, assigned_rids, pallet_dict)

        # 4. Monitor disruptions & execute targeted repair
        events = self.event_generator.check_events(self.sim_time, dt, self.tasks)
        for ev in events:
            self._apply_repair_event(ev)

        # 5. Manage drone RTB flight & wireless pad charging lifecycle
        self._update_drone_charging_lifecycle()

        # 6. Dispatch next operations to newly idle robots
        self._dispatch_robot_routes()

        # 7. Periodic telemetry snapshot
        self._sample_telemetry(force=False)

    def _start_task_execution(
        self,
        task: Task,
        assigned_rids: List[str],
        pallet_dict: Dict[str, Pallet]
    ) -> None:
        """Transitions a synchronized coalition from rendezvous at initial_pose into active execution."""
        task.is_in_progress = True
        task.locked_start_time = self.sim_time
        self._task_exec_elapsed[task.id] = 0.0

        ground_partners = [rid for rid in assigned_rids if not self.fleet.robots[rid].is_aerial]
        aerial_partners = [rid for rid in assigned_rids if self.fleet.robots[rid].is_aerial]

        # Link coalition partners for visual telemetry beam rendering
        for arid in aerial_partners:
            if ground_partners:
                self.fleet.robots[arid].partner_robot_id = ground_partners[0]
        for grid_id in ground_partners:
            if aerial_partners:
                self.fleet.robots[grid_id].partner_robot_id = aerial_partners[0]

        # Attach physical pallet to ground carrier
        p_obj = self._resolve_pallet_for_task(task, pallet_dict)
        if p_obj is not None and ground_partners:
            carrier = self.fleet.robots[ground_partners[0]]
            carrier.carrying_pallet_id = p_obj.id
            p_obj.lifted_by_robot_id = carrier.id
            if task.task_type == "sorting":
                # Pop pallet from staging slot stack when sorting begins
                for slot in self.warehouse_map.staging_slots:
                    if p_obj in slot.pallets:
                        slot.pallets.remove(p_obj)
                        for idx, rem_p in enumerate(slot.pallets):
                            rem_p.stack_position = idx
                        break
                p_obj.state = PalletState.IN_TRANSIT_TO_AISLE
            else:
                p_obj.state = PalletState.IN_TRANSIT_TO_STAGING

        for rid in assigned_rids:
            r_obj = self.fleet.robots[rid]
            tx, ty = task.terminal_pose[0], task.terminal_pose[1]
            if r_obj.is_aerial:
                tx = min(self.warehouse_map.width - 2.0, tx + 0.5)
                ty = min(self.warehouse_map.height - 2.0, ty + 0.5)

            exec_path, _ = self.prm_planner.plan_path(
                r_obj.x, r_obj.y,
                tx, ty,
                is_aerial=r_obj.is_aerial,
                narrow_capable=(r_obj.species.traits[6] > 0.5)
            )
            r_obj.set_path(exec_path)
            if r_obj.is_aerial:
                r_obj.state = RobotState.GUIDING
            elif task.task_type == "stacking":
                r_obj.state = RobotState.STAGING
            elif task.task_type == "transport":
                r_obj.state = RobotState.LIFTING if len(exec_path) <= 1 else RobotState.MOVING
            self._robot_nav_phase[rid] = "executing" if exec_path and len(exec_path) > 1 else "done_exec_path"

    def _complete_task_execution(
        self,
        task: Task,
        assigned_rids: List[str],
        pallet_dict: Dict[str, Pallet]
    ) -> None:
        """Finalizes task completion, updates pallet/slot state, and releases coalition robots."""
        task.is_in_progress = False
        task.is_completed = True
        self.completed_tasks_count += 1

        for rid in assigned_rids:
            r_obj = self.fleet.robots[rid]
            r_obj.carrying_pallet_id = None
            r_obj.partner_robot_id = None
            r_obj.current_task_id = None
            r_obj.current_path = []
            r_obj.path_index = 0
            r_obj.state = RobotState.IDLE
            self._robot_nav_phase.pop(rid, None)

        self._handle_pallet_after_task(task, pallet_dict)

    def _resolve_pallet_for_task(self, task: Task, pallet_dict: Dict[str, Pallet]) -> Optional[Pallet]:
        """Finds the Pallet associated with a task via pallet_id or naming convention."""
        if task.pallet_id and task.pallet_id in pallet_dict:
            return pallet_dict[task.pallet_id]
        for pid, p in pallet_dict.items():
            if task.id.endswith(pid):
                return p
        return None

    def _update_drone_charging_lifecycle(self) -> None:
        """Routes depleted drones to wireless charging pads and re-integrates recharged drones."""
        drones = self.fleet.get_robots_by_species("drone")
        for idx, drone in enumerate(drones):
            if drone.drone_battery is None:
                continue
            pad_x = min(55.0, 42.0 + idx * 4.5)
            pad_y = 5.5

            if drone.state == RobotState.LOW_BATTERY and self._robot_nav_phase.get(drone.id) != "to_charger":
                drone.carrying_pallet_id = None
                drone.partner_robot_id = None
                drone.current_task_id = None
                path, _ = self.prm_planner.plan_path(
                    drone.x, drone.y, pad_x, pad_y,
                    is_aerial=True, narrow_capable=True
                )
                drone.current_path = path
                drone.path_index = 0
                drone.state = RobotState.LOW_BATTERY
                self._robot_nav_phase[drone.id] = "to_charger"
                if not path or math.hypot(drone.x - pad_x, drone.y - pad_y) < 0.5:
                    self._robot_nav_phase[drone.id] = "charging_docked"
                    drone.state = RobotState.CHARGING

            elif drone.state == RobotState.CHARGING and drone.drone_battery.is_fully_charged():
                drone.state = RobotState.IDLE
                self._robot_nav_phase.pop(drone.id, None)
                self.event_generator.clear_drone_flag(drone.id)
                ev = RepairEvent(
                    event_type=EventType.NEW_AGENT,
                    timestamp=self.sim_time,
                    robot_id=drone.id,
                    details={"species": "drone", "reason": "recharged_100pct"}
                )
                self._apply_repair_event(ev)

    def _apply_repair_event(self, ev: RepairEvent) -> None:
        """Executes targeted repair on an incoming RepairEvent and records repair latency."""
        self.recent_events.append(ev)
        self.repair_count += 1
        if self.current_allocation_node is not None:
            self.scheduler.current_time = self.sim_time
            t0 = time.time()
            self.current_allocation_node = self.repair_module.handle_event(
                ev, self.tasks, self.precedence_constraints, self.current_allocation_node
            )
            self.last_repair_latency_ms = (time.time() - t0) * 1000.0
            self.last_bottleneck_diag = self.repair_module.analyze_bottleneck_and_role_shift(
                self.tasks, disruption_time=self.sim_time
            )
            self._sync_task_metadata_from_node()

    def trigger_forklift_disruption(
        self,
        num_failures: int = 1,
        use_adaptive_reallocation: bool = True
    ) -> List[str]:
        """
        Triggers mechanical breakdown on up to `num_failures` operational forklifts
        and recovers via Bottleneck-Aware Adaptive Role Reallocation (or native Targeted Repair).

        Returns:
            List[str]: IDs of the newly disabled forklifts.
        """
        healthy_fls = [
            r for r in self.fleet.get_robots_by_species("forklift")
            if r.is_operational
        ]
        # Keep at least 1 operational forklift so vertical stacking remains physically feasible
        max_can_fail = max(0, len(healthy_fls) - 1)
        to_fail = [r.id for r in healthy_fls[-min(num_failures, max_can_fail):]] if max_can_fail > 0 else []
        if not to_fail:
            return []

        # Detach any pallet carried by a failing forklift at its current floor pose
        pallet_dict = {p.id: p for p in self.pallets}
        task_dict = {t.id: t for t in self.tasks}
        for rid in to_fail:
            r_obj = self.fleet.robots[rid]
            if r_obj.carrying_pallet_id and r_obj.carrying_pallet_id in pallet_dict:
                p_obj = pallet_dict[r_obj.carrying_pallet_id]
                p_obj.lifted_by_robot_id = None
                if r_obj.current_task_id and r_obj.current_task_id in task_dict:
                    t_interrupted = task_dict[r_obj.current_task_id]
                    t_interrupted.initial_pose = (r_obj.x, r_obj.y, 0.0)
                r_obj.carrying_pallet_id = None
            self._robot_nav_phase.pop(rid, None)

        self.scheduler.current_time = self.sim_time
        t0 = time.time()
        if use_adaptive_reallocation and self.current_allocation_node is not None:
            self.current_allocation_node, diag = self.repair_module.adaptive_role_reallocation(
                failed_robot_ids=to_fail,
                disruption_time=self.sim_time,
                tasks=self.tasks,
                precedence_constraints=self.precedence_constraints,
                current_node=self.current_allocation_node
            )
            self.last_bottleneck_diag = diag
            ev = RepairEvent(
                event_type=EventType.AGENT_FAILURE,
                timestamp=self.sim_time,
                robot_id=",".join(to_fail),
                details={
                    "mode": "adaptive_role_reallocation",
                    "failed": to_fail,
                    "iw_share": round(diag.get("optimal_iw_transport_share", 0.0), 2),
                    "offloaded": diag.get("offloaded_transport_tasks", 0)
                }
            )
            self.recent_events.append(ev)
            self.repair_count += 1
        else:
            for rid in to_fail:
                ev = RepairEvent(
                    event_type=EventType.AGENT_FAILURE,
                    timestamp=self.sim_time,
                    robot_id=rid,
                    details={"reason": "forklift_hydraulic_fault"}
                )
                if self.current_allocation_node is not None:
                    self.current_allocation_node = self.repair_module.handle_event(
                        ev, self.tasks, self.precedence_constraints, self.current_allocation_node
                    )
                self.recent_events.append(ev)
                self.repair_count += 1

        self.last_repair_latency_ms = (time.time() - t0) * 1000.0
        self._sync_task_metadata_from_node()
        self._dispatch_robot_routes()
        return to_fail

    def _create_tasks_for_pallet(self, pallet: Pallet) -> None:
        """
        Creates a 3-phase warehouse logistics workflow for an incoming pallet:
        1. Transport (Receiving Dock -> Staging Dropoff): Forklift or iw.hub AMR (+ Drone escort if heavy).
        2. Stacking  (Staging Dropoff -> Vertical Staging Slot): Forklift ONLY (+ Drone HD camera).
        3. Sorting   (Staging Slot -> Narrow Aisle A-D Rack Bin): iw.hub AMR ONLY (+ Drone nav beacon).
        """
        idx = self._pallet_cursor
        self._pallet_cursor += 1

        # Select staging slot with capacity
        candidate_slots = [s for s in self.warehouse_map.staging_slots if s.can_accept(pallet)]
        slot = candidate_slots[idx % len(candidate_slots)] if candidate_slots else self.warehouse_map.staging_slots[idx % len(self.warehouse_map.staging_slots)]
        pallet.target_slot_id = slot.slot_id

        # Select narrow aisle A-D and collision-free rack storage coordinate
        aisle_zone = self.warehouse_map.zones[2 + (idx % 4)]
        rack_x_options = [10.0, 20.0, 28.0, 36.0, 50.0]
        aisle_x = rack_x_options[idx % len(rack_x_options)]
        aisle_y = aisle_zone.center[1]

        has_drones = (
            self.use_aerial_supervision
            and any(r.is_operational for r in self.fleet.get_robots_by_species("drone"))
        )

        t_trans_id = f"transport_{pallet.id}"
        t_stack_id = f"stack_{pallet.id}"
        t_sort_id = f"sort_{pallet.id}"

        drop_x = max(22.5, slot.x - 1.8)
        drop_y = slot.y

        # Check if forklift scarcity already warrants steering transport to iw.hub AMRs
        diag = self.repair_module.analyze_bottleneck_and_role_shift(self.tasks, disruption_time=self.sim_time)
        steer_to_iwhub = (
            diag["n_iw"] > 0 and (diag["imbalance_sec"] > 6.0 or diag["optimal_iw_transport_share"] > 0.65)
        )

        # Phase 1: Transport (Receiving -> Staging)
        if pallet.is_heavy() and has_drones:
            desired_trans = [1.0, 1.5, 0.0, 0.0, 1.0, 0.0, 1.0 if steer_to_iwhub else 0.0, 1.0]
        else:
            desired_trans = [0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 1.0 if steer_to_iwhub else 0.0, 0.0]

        task_trans = Task(
            id=t_trans_id,
            name=f"Transport {pallet.id} ({pallet.color.value})",
            duration=10.0,
            desired_traits=desired_trans,
            initial_pose=(pallet.current_x, pallet.current_y, 0.0),
            terminal_pose=(drop_x, drop_y, 0.0),
            task_type="transport",
            release_time=self.sim_time,
            pallet_id=pallet.id
        )

        # Phase 2: Vertical Stacking (Forklift ONLY + optional Drone 20MP camera)
        desired_stack = (
            [1.0, 1.5, 20.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            if has_drones else
            [0.0, 1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        )
        task_stack = Task(
            id=t_stack_id,
            name=f"Stack {pallet.id} -> {slot.slot_id}",
            duration=11.0,
            desired_traits=desired_stack,
            initial_pose=(drop_x, drop_y, 0.0),
            terminal_pose=(slot.x, slot.y, 0.0),
            task_type="stacking",
            release_time=self.sim_time,
            pallet_id=pallet.id
        )

        # Phase 3: Narrow-Aisle Sorting (iw.hub ONLY + optional Drone nav signal)
        desired_sort = (
            [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
            if has_drones else
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        )
        task_sort = Task(
            id=t_sort_id,
            name=f"Sort {pallet.id} -> {aisle_zone.name}",
            duration=13.0,
            desired_traits=desired_sort,
            initial_pose=(slot.x, slot.y, 0.0),
            terminal_pose=(aisle_x, aisle_y, 0.0),
            task_type="sorting",
            release_time=self.sim_time,
            pallet_id=pallet.id
        )

        self.add_task(task_trans)
        self.add_task(task_stack)
        self.add_task(task_sort)
        self.add_precedence(t_trans_id, t_stack_id)
        self.add_precedence(t_stack_id, t_sort_id)

        # Incremental warm-started allocation when simulation is already running
        if self.current_allocation_node is not None:
            self.scheduler.current_time = self.sim_time
            seed_assign = copy.deepcopy(self.current_allocation_node.assignment)
            seed_assign[t_trans_id] = []
            seed_assign[t_stack_id] = []
            seed_assign[t_sort_id] = []

            c_lb, c_ub = compute_makespan_bounds(self.tasks)
            seed_sched = self.scheduler.schedule(self.tasks, self.precedence_constraints, seed_assign)
            seed_apr = compute_apr(self.tasks, seed_assign, self.fleet)
            seed_nsq = compute_nsq(seed_sched.makespan, c_lb, c_ub)
            seed_node = AllocationNode(
                assignment=seed_assign,
                schedule=seed_sched,
                apr=seed_apr,
                nsq=seed_nsq,
                tetaq=compute_tetaq(seed_apr, seed_nsq, self.gbfs.alpha),
                depth=self.current_allocation_node.depth
            )
            t0 = time.time()
            updated = self.gbfs.search(self.tasks, self.precedence_constraints, initial_node=seed_node)
            self.last_repair_latency_ms = (time.time() - t0) * 1000.0
            if updated is not None:
                self.current_allocation_node = updated
                self._sync_task_metadata_from_node()

    def _handle_pallet_after_task(self, task: Task, pallet_dict: Dict[str, Pallet]) -> None:
        """Updates physical pallet pose, vertical StagingSlot stack, and lifecycle state."""
        p = self._resolve_pallet_for_task(task, pallet_dict)
        if p is None:
            return
        p.lifted_by_robot_id = None
        p.current_x = task.terminal_pose[0]
        p.current_y = task.terminal_pose[1]
        p.current_yaw = 0.0

        if task.task_type == "transport" or task.id.startswith("task_stage_"):
            p.state = PalletState.STAGED
        elif task.task_type == "stacking":
            p.state = PalletState.STAGED
            for slot in self.warehouse_map.staging_slots:
                if math.hypot(slot.x - task.terminal_pose[0], slot.y - task.terminal_pose[1]) < 2.0:
                    if p not in slot.pallets:
                        if not slot.add_pallet(p):
                            p.current_x = slot.x
                            p.current_y = slot.y
                    break
        elif task.task_type == "sorting" or task.id.startswith("task_store_"):
            p.state = PalletState.STORED

    def _sample_telemetry(self, force: bool = False) -> None:
        """Records periodic simulation telemetry snapshots for live dashboards and plots."""
        if not force and (self.sim_time - self._last_telemetry_sample) < 1.0:
            return
        self._last_telemetry_sample = self.sim_time

        node = self.current_allocation_node
        makespan = node.schedule.makespan if (node and node.schedule) else 0.0
        apr = node.apr if node else 0.0
        nsq = node.nsq if node else 0.0
        tetaq = node.tetaq if node else 0.0

        busy_fl = sum(
            1 for r in self.fleet.get_robots_by_species("forklift")
            if r.is_operational and r.state != RobotState.IDLE
        )
        busy_iw = sum(
            1 for r in self.fleet.get_robots_by_species("iwhub")
            if r.is_operational and r.state != RobotState.IDLE
        )
        busy_dr = sum(
            1 for r in self.fleet.get_robots_by_species("drone")
            if r.is_operational and r.state != RobotState.IDLE
        )

        self.telemetry_history.append({
            "sim_time": round(self.sim_time, 2),
            "makespan": round(makespan, 2),
            "apr": round(apr, 4),
            "nsq": round(nsq, 4),
            "tetaq": round(tetaq, 4),
            "completed_tasks": self.completed_tasks_count,
            "total_tasks": len(self.tasks),
            "repairs": self.repair_count,
            "busy_fl": busy_fl,
            "busy_iw": busy_iw,
            "busy_dr": busy_dr,
        })
