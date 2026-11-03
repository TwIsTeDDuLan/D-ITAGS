"""
Targeted Repair Module for Dynamic Multi-Robot Task Allocation.

Implements the incremental targeted repair procedures from D-ITAGS Section V (Fig. 2):
1. `TASK_DELAY`: Re-schedules active tasks via MILP without modifying robot coalitions.
2. `AGENT_FAILURE`: Strips the disabled robot from incomplete tasks, constructs a partial
   AllocationNode, and performs warm-started GBFS search (yielding >300x speedup vs replanning).
3. `AGENT_DEGRADED`: Updates kinematic transit speeds and recalculates temporal schedule.
4. `INCREASED_TRAITS`: Expands coalitions if new payload requirements (e.g. 150kg pallet)
   exceed currently allocated robot capacities.
5. `TASK_ABORTED`: Drops cancelled tasks and re-solves remaining temporal schedule.
6. `NEW_AGENT`: Tests whether integrating newly available robots improves system makespan.
"""

import copy
from typing import List, Dict, Tuple, Optional
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.greedy_best_first import GreedyBestFirstSearch
from warehouse_ditags.task_allocation.heuristics import compute_apr, compute_nsq, compute_tetaq
from warehouse_ditags.scheduling.bounds import compute_makespan_bounds


class TargetedRepairModule:
    """
    Executes localized graph repair on existing allocations upon environmental events.

    Attributes:
        fleet (Fleet): Robot fleet manager.
        gbfs (GreedyBestFirstSearch): GBFS engine used for warm-started repairs.
        scheduler (MILPScheduler): Fast temporal scheduler.
    """

    def __init__(
        self,
        fleet: Fleet,
        gbfs: GreedyBestFirstSearch
    ):
        """
        Initializes the repair module.

        Args:
            fleet: Active Fleet instance.
            gbfs: GreedyBestFirstSearch instance.
        """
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

        Args:
            event: RepairEvent instance with event_type and metadata.
            tasks: Current list of tasks.
            precedence_constraints: Active precedence edges.
            current_node: Current active AllocationNode.

        Returns:
            AllocationNode: Repaired complete AllocationNode.
        """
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
            if t.id == task_id:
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

    def _repair_agent_failure(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """
        Removes failed robot from incomplete tasks and executes warm-started GBFS.
        Achieves orders of magnitude speedup over replanning from scratch.
        """
        failed_robot_id = event.robot_id
        new_assignment = copy.deepcopy(current_node.assignment)

        # Remove failed robot from all incomplete tasks
        for t in tasks:
            if not t.is_completed and t.id in new_assignment:
                if failed_robot_id in new_assignment[t.id]:
                    new_assignment[t.id].remove(failed_robot_id)

        # Mark disabled in fleet
        if failed_robot_id in self.fleet.robots:
            self.fleet.robots[failed_robot_id].state = self.fleet.robots[failed_robot_id].state.LOW_BATTERY

        # Compute partial node heuristics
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

        # Warm-started targeted repair search
        repaired_node = self.gbfs.search(tasks, precedence_constraints, initial_node=partial_node)
        return repaired_node if repaired_node is not None else partial_node

    def _repair_agent_degraded(
        self,
        event: RepairEvent,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        current_node: AllocationNode
    ) -> AllocationNode:
        """Halves velocity of degraded robot and re-solves temporal schedule."""
        degraded_robot_id = event.robot_id
        speed_factor = event.details.get("speed_factor", 0.5)

        if degraded_robot_id in self.fleet.robots:
            self.fleet.robots[degraded_robot_id].species.speed *= speed_factor

        return self._repair_task_delay(event, tasks, precedence_constraints, current_node)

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
            if t.id == task_id and new_desired is not None:
                t.desired_traits = new_desired
                break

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
        """Evaluates whether integrating a newly available agent lowers total makespan."""
        candidate = self.gbfs.search(tasks, precedence_constraints)
        if candidate and candidate.schedule and candidate.schedule.makespan < current_node.schedule.makespan:
            return candidate
        return current_node
