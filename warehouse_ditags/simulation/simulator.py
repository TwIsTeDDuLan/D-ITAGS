"""
Warehouse Simulation Engine & System Coordinator for D-ITAGS.

Central orchestrator linking:
1. Environment: `WarehouseMap`, `Zone`, `StagingSlot`, and `Pallet` entities.
2. Heterogeneous Fleet: Drones, Forklifts, and iw.hub AMRs.
3. Motion Planning: `PRMPlanner` with continuous SE(2) collision checking.
4. Scheduling: `MILPScheduler` (Gurobi optimizer).
5. Task Allocation: `GreedyBestFirstSearch` on the allocation graph.
6. Targeted Repair: `TargetedRepairModule` for fast online dynamic adaptation.
7. Cargo Inflow: `PalletArrivalStream` generating multi-phase coalition transport missions.
"""

import math
from typing import List, Dict, Tuple, Optional
from warehouse_ditags.environment.warehouse_map import WarehouseMap
from warehouse_ditags.environment.pallet import Pallet, PalletColor, PalletState, StagingSlot
from warehouse_ditags.robots.fleet import Fleet, create_default_fleet
from warehouse_ditags.robots.robot import Robot, RobotState
from warehouse_ditags.motion_planning.prm_planner import PRMPlanner
from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.scheduling.milp_scheduler import MILPScheduler
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.greedy_best_first import GreedyBestFirstSearch
from warehouse_ditags.targeted_repair.repair_module import TargetedRepairModule
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.simulation.pallet_stream import PalletArrivalStream
from warehouse_ditags.simulation.event_generator import EventGenerator


class WarehouseSimulator:
    """
    Real-time continuous D-ITAGS multi-robot warehouse simulation coordinator.

    Attributes:
        warehouse_map (WarehouseMap): 60x50m environment with occupancy grids.
        fleet (Fleet): Fleet instance holding active robots and species.
        prm_planner (PRMPlanner): Continuous SE(2) roadmap motion planner.
        scheduler (MILPScheduler): Gurobi MILP temporal makespan solver.
        gbfs (GreedyBestFirstSearch): Coalition allocation search engine.
        repair_module (TargetedRepairModule): Online targeted repair logic.
        pallet_stream (PalletArrivalStream): Inbound dynamic cargo stream.
        event_generator (EventGenerator): Disruption monitor and event trigger.
        tasks (List[Task]): Current set of warehouse tasks.
        precedence_constraints (List[Tuple[str, str]]): Task dependency DAG edges.
        current_allocation_node (Optional[AllocationNode]): Active allocation and schedule state.
        pallets (List[Pallet]): Active physical pallets in the facility.
        sim_time (float): Elapsed simulation clock in seconds.
        recent_events (List[RepairEvent]): Log of triggered disruption events.
        completed_tasks_count (int): Counter of finished operations.
        repair_count (int): Counter of executed targeted repair routines.
    """

    def __init__(
        self,
        map_width: float = 60.0,
        map_height: float = 50.0,
        fleet: Optional[Fleet] = None,
        alpha: float = 0.3
    ):
        """
        Initializes the simulation environment and algorithm components.

        Args:
            map_width: Warehouse width in meters (default 60.0).
            map_height: Warehouse depth in meters (default 50.0).
            fleet: Optional custom Fleet. If None, default heterogeneous fleet is created.
            alpha: TETAQ trade-off parameter (default 0.3).
        """
        self.warehouse_map = WarehouseMap(width=map_width, height=map_height)
        self.fleet = fleet or create_default_fleet()
        self.prm_planner = PRMPlanner(self.warehouse_map)
        self.scheduler = MILPScheduler(self.fleet, self.prm_planner)
        self.gbfs = GreedyBestFirstSearch(self.fleet, self.scheduler, alpha=alpha)
        self.repair_module = TargetedRepairModule(self.fleet, self.gbfs)
        self.pallet_stream = PalletArrivalStream()
        self.event_generator = EventGenerator(self.fleet)

        self.tasks: List[Task] = []
        self.precedence_constraints: List[Tuple[str, str]] = []
        self.current_allocation_node: Optional[AllocationNode] = None
        self.pallets: List[Pallet] = []

        self.sim_time: float = 0.0
        self.recent_events: List[RepairEvent] = []
        self.completed_tasks_count: int = 0
        self.repair_count: int = 0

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
            self.current_allocation_node = self.gbfs.search(self.tasks, self.precedence_constraints)
            self._dispatch_robot_routes()

    def _dispatch_robot_routes(self) -> None:
        """Dispatches next assigned tasks to idle robots whose precedence constraints are met."""
        if not self.current_allocation_node or not self.current_allocation_node.schedule:
            return

        sched = self.current_allocation_node.schedule
        task_dict = {t.id: t for t in self.tasks}

        for r_id, assigned_tasks in sched.robot_routes.items():
            if r_id not in self.fleet.robots:
                continue
            robot = self.fleet.robots[r_id]
            if robot.state == RobotState.IDLE and assigned_tasks:
                next_task_id = assigned_tasks[0]
                task = task_dict.get(next_task_id)
                if task and not task.is_completed and not task.is_in_progress:
                    # Check precedence constraints
                    can_start = True
                    for pred_id, succ_id in self.precedence_constraints:
                        if succ_id == next_task_id:
                            pred_task = task_dict.get(pred_id)
                            if pred_task and not pred_task.is_completed:
                                can_start = False
                                break

                    if can_start:
                        # Plan PRM transit path to task initial pose
                        path, _ = self.prm_planner.plan_path(
                            robot.x, robot.y,
                            task.initial_pose[0], task.initial_pose[1],
                            is_aerial=robot.is_aerial,
                            narrow_capable=(robot.species.traits[6] > 0.5)
                        )
                        robot.set_path(path)
                        robot.current_task_id = next_task_id

    def step(self, dt: float) -> None:
        """
        Advances the simulation forward by dt seconds.

        Performs:
        1. Checks dynamic pallet arrival stream and generates tasks.
        2. Advances robot SE(2) trajectories and updates task progress.
        3. Monitors drone battery and triggers RTB charging if low.
        4. Detects disruptions and triggers TargetedRepairModule.
        5. Dispatches newly available operations to idle robots.

        Args:
            dt: Discrete simulation step size in seconds.
        """
        self.sim_time += dt

        # 1. Check dynamic pallet stream
        new_pallet = self.pallet_stream.step(dt)
        if new_pallet is not None:
            self.pallets.append(new_pallet)
            self._create_tasks_for_pallet(new_pallet)

        # 2. Update robot motions and task states
        task_dict = {t.id: t for t in self.tasks}
        for r_id, robot in self.fleet.robots.items():
            reached_dest = robot.step_motion(dt)

            if robot.current_task_id:
                task = task_dict.get(robot.current_task_id)
                if task:
                    # If robot arrived at task start pose, initiate task execution
                    if reached_dest and not task.is_in_progress:
                        task.is_in_progress = True
                        exec_path, _ = self.prm_planner.plan_path(
                            task.initial_pose[0], task.initial_pose[1],
                            task.terminal_pose[0], task.terminal_pose[1],
                            is_aerial=robot.is_aerial,
                            narrow_capable=(robot.species.traits[6] > 0.5)
                        )
                        robot.set_path(exec_path)

                    elif reached_dest and task.is_in_progress:
                        # Task execution completed
                        task.is_in_progress = False
                        task.is_completed = True
                        robot.current_task_id = None
                        robot.state = RobotState.IDLE
                        self.completed_tasks_count += 1
                        self._handle_pallet_after_task(task)

            # Drone battery recharge behavior at charging pad
            if robot.is_aerial and robot.drone_battery is not None:
                if robot.drone_battery.needs_charge() and robot.state == RobotState.IDLE:
                    charging_zone = self.warehouse_map.zones[-1]  # Charging pad
                    path, _ = self.prm_planner.plan_path(
                        robot.x, robot.y, charging_zone.center[0], charging_zone.center[1],
                        is_aerial=True, narrow_capable=True
                    )
                    robot.set_path(path)
                    robot.state = RobotState.CHARGING
                elif robot.state == RobotState.CHARGING and robot.drone_battery.is_fully_charged():
                    robot.state = RobotState.IDLE

        # 3. Check for dynamic events and execute targeted repair
        events = self.event_generator.check_events(self.sim_time, dt, self.tasks)
        for ev in events:
            self.recent_events.append(ev)
            self.repair_count += 1
            if self.current_allocation_node is not None:
                self.current_allocation_node = self.repair_module.handle_event(
                    ev, self.tasks, self.precedence_constraints, self.current_allocation_node
                )

        # 4. Dispatch routes to newly idle robots
        self._dispatch_robot_routes()

    def _create_tasks_for_pallet(self, pallet: Pallet) -> None:
        """
        Creates two-phase coalition tasks for an incoming pallet:
        - Phase 1: Receiving -> Staging slot (Requires Forklift lift 500kg + Drone camera 20MP).
        - Phase 2: Staging slot -> Rack Aisle (Requires iw.hub narrow 1 + Drone nav signal 1).
        """
        slot = self.warehouse_map.staging_slots[pallet.color.value.__hash__() % len(self.warehouse_map.staging_slots)]
        t1_id = f"task_stage_{pallet.id}"
        t2_id = f"task_store_{pallet.id}"

        # Phase 1: Forklift (lift 500) + Drone (camera 20)
        desired_phase1 = [1.0, 1.5, 20.0, 0.0, 8.0, pallet.weight, 0.0, 1.0]
        task_phase1 = Task(
            id=t1_id,
            name=f"Stage {pallet.id} ({pallet.color.value})",
            duration=12.0,
            desired_traits=desired_phase1,
            initial_pose=(pallet.current_x, pallet.current_y, 0.0),
            terminal_pose=(slot.x, slot.y, 0.0)
        )

        # Phase 2: iw.hub (narrow capable 1, lift 1000) + Drone (nav signal 1)
        aisle_zone = self.warehouse_map.zones[2 + (self.completed_tasks_count % 4)]
        aisle_x, aisle_y = aisle_zone.center
        desired_phase2 = [1.0, 2.0, 20.0, 0.0, 8.0, pallet.weight, 1.0, 1.0]
        task_phase2 = Task(
            id=t2_id,
            name=f"Store {pallet.id} in {aisle_zone.name}",
            duration=18.0,
            desired_traits=desired_phase2,
            initial_pose=(slot.x, slot.y, 0.0),
            terminal_pose=(aisle_x, aisle_y, 0.0)
        )

        self.add_task(task_phase1)
        self.add_task(task_phase2)
        self.add_precedence(t1_id, t2_id)

        # Trigger incremental allocation search for newly arrived tasks
        if self.current_allocation_node is not None:
            self.current_allocation_node = self.gbfs.search(self.tasks, self.precedence_constraints)

    def _handle_pallet_after_task(self, task: Task) -> None:
        """Updates pallet position and state after task completion."""
        for p in self.pallets:
            if f"task_stage_{p.id}" == task.id:
                p.current_x = task.terminal_pose[0]
                p.current_y = task.terminal_pose[1]
                p.state = PalletState.STAGED
            elif f"task_store_{p.id}" == task.id:
                p.current_x = task.terminal_pose[0]
                p.current_y = task.terminal_pose[1]
                p.state = PalletState.STORED
