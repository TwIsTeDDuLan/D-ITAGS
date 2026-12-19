"""
Greedy Best-First Search (GBFS) Task Allocation Engine for D-ITAGS.

Implements the interleaved task allocation and scheduling search algorithm
(ITAGS / D-ITAGS Section III & IV):
1. Starts from an empty or warm-started allocation node.
2. Identifies tasks with unsatisfied trait deficits (APR > 0).
3. Generates successor coalitions by matching robot capabilities to deficits.
4. Solves candidate schedules via MILPScheduler.
5. Computes APR, NSQ, and TETAQ for child nodes.
6. Returns the first complete, optimal allocation (APR <= 1e-6).
"""

import copy
from typing import List, Dict, Tuple, Optional
import numpy as np

from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.scheduling.bounds import compute_makespan_bounds
from warehouse_ditags.scheduling.milp_scheduler import MILPScheduler
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.task_allocation.allocation_node import AllocationNode
from warehouse_ditags.task_allocation.allocation_graph import AllocationGraph
from warehouse_ditags.task_allocation.heuristics import compute_apr, compute_nsq, compute_tetaq
from warehouse_ditags.task_allocation.eligibility import is_robot_eligible_for_task


class GreedyBestFirstSearch:
    """
    Greedy Best-First Search over the multi-robot coalition allocation space.

    Attributes:
        fleet (Fleet): Robot fleet providing species and capabilities.
        scheduler (MILPScheduler): Solves temporal constraints and makespan.
        alpha (float): Balancing parameter between APR and NSQ (default 0.3).
        max_iterations (int): Maximum node expansion safety cutoff (default 500).
        graph (AllocationGraph): Maintains Open, Closed, and Pruned queues.
    """

    def __init__(
        self,
        fleet: Fleet,
        scheduler: MILPScheduler,
        alpha: float = 0.3,
        max_iterations: int = 500
    ):
        """
        Initializes the search engine.

        Args:
            fleet: Active Fleet instance.
            scheduler: MILPScheduler instance.
            alpha: Weighting coefficient for TETAQ = alpha * APR + (1 - alpha) * NSQ.
            max_iterations: Search iteration budget.
        """
        self.fleet = fleet
        self.scheduler = scheduler
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.graph = AllocationGraph()
        self.nodes_expanded: int = 0
        self.candidates_evaluated: int = 0

    def reset_stats(self) -> None:
        """Resets search profiling metrics."""
        self.nodes_expanded = 0
        self.candidates_evaluated = 0

    def search(
        self,
        tasks: List[Task],
        precedence_constraints: List[Tuple[str, str]],
        initial_node: Optional[AllocationNode] = None
    ) -> Optional[AllocationNode]:
        """
        Executes GBFS to find a complete coalition allocation satisfying all task requirements.

        Workflow:
        1. If initial_node is None, initializes root node with empty assignments.
        2. If initial_node is provided (Targeted Repair), enqueues it for warm-started search.
        3. Pops lowest TETAQ node from the open set.
        4. If node has APR <= 1e-6, returns as optimal complete allocation.
        5. Otherwise, identifies the first under-allocated task and branches by adding candidate robots.

        Args:
            tasks: List of active Task instances.
            precedence_constraints: DAG edges as (pred_id, succ_id) pairs.
            initial_node: Optional warm-start node from TargetedRepairModule.

        Returns:
            Optional[AllocationNode]: Best complete AllocationNode, or None if no valid allocation exists.
        """
        if not tasks:
            return AllocationNode()

        c_lb, c_ub = compute_makespan_bounds(tasks)

        # Initialize root node if not provided
        if initial_node is None:
            root_assignment: Dict[str, List[str]] = {t.id: [] for t in tasks}
            root_sched = self.scheduler.schedule(tasks, precedence_constraints, root_assignment)
            root_apr = compute_apr(tasks, root_assignment, self.fleet)
            root_nsq = compute_nsq(root_sched.makespan, c_lb, c_ub)
            root_tetaq = compute_tetaq(root_apr, root_nsq, self.alpha)

            root = AllocationNode(
                assignment=root_assignment,
                schedule=root_sched,
                apr=root_apr,
                nsq=root_nsq,
                tetaq=root_tetaq,
                depth=0
            )
            self.graph.clear()
            self.graph.push_open(root)
        else:
            self.graph.clear()
            self.graph.push_open(initial_node)

        best_complete_node: Optional[AllocationNode] = None
        iterations = 0

        while not self.graph.is_empty() and iterations < self.max_iterations:
            iterations += 1
            curr_node = self.graph.pop_open()
            if curr_node is None:
                break

            self.nodes_expanded += 1
            self.graph.close_node(curr_node)

            # Check if this allocation is complete (all task desired traits satisfied)
            if curr_node.is_complete_allocation():
                if best_complete_node is None or (curr_node.schedule and curr_node.schedule.makespan < best_complete_node.schedule.makespan):
                    best_complete_node = curr_node
                    break

            # Find next task that has unsatisfied trait deficit
            under_allocated_task = self._find_first_under_allocated_task(tasks, curr_node.assignment)
            if under_allocated_task is None:
                continue

            # Generate child nodes by assigning candidate robots to this task
            candidate_robots = self._get_candidate_robots_for_task(under_allocated_task, curr_node.assignment)
            for r_id in candidate_robots:
                self.candidates_evaluated += 1
                new_assignment = copy.deepcopy(curr_node.assignment)
                if r_id not in new_assignment[under_allocated_task.id]:
                    new_assignment[under_allocated_task.id].append(r_id)

                    new_sched = self.scheduler.schedule(tasks, precedence_constraints, new_assignment)
                    new_apr = compute_apr(tasks, new_assignment, self.fleet)
                    new_nsq = compute_nsq(new_sched.makespan, c_lb, c_ub)
                    new_tetaq = compute_tetaq(new_apr, new_nsq, self.alpha)

                    child = AllocationNode(
                        assignment=new_assignment,
                        schedule=new_sched,
                        apr=new_apr,
                        nsq=new_nsq,
                        tetaq=new_tetaq,
                        depth=curr_node.depth + 1,
                        parent=curr_node
                    )
                    if not new_sched.is_feasible:
                        self.graph.prune_node(child)
                    else:
                        self.graph.push_open(child)

        return best_complete_node

    def _find_first_under_allocated_task(
        self,
        tasks: List[Task],
        assignment: Dict[str, List[str]]
    ) -> Optional[Task]:
        """Identifies the first task in the task list that still has positive trait deficit."""
        species_index_map = self.fleet.get_species_index_map()
        q_matrix = self.fleet.get_species_trait_matrix()
        num_species = len(species_index_map)

        for task in tasks:
            if task.is_completed or getattr(task, "locked_start_time", None) is not None:
                continue
            desired = task.get_desired_traits_vector()
            assigned_r = assignment.get(task.id, [])

            a_vec = np.zeros(num_species, dtype=np.float64)
            for r_id in assigned_r:
                if r_id in self.fleet.robots:
                    spec_name = self.fleet.robots[r_id].species_name
                    if spec_name in species_index_map:
                        a_vec[species_index_map[spec_name]] += 1.0

            avail = a_vec @ q_matrix
            deficit = np.maximum(desired - avail, 0.0)
            if np.sum(deficit) > 1e-4:
                return task

        return None

    def _get_candidate_robots_for_task(
        self,
        task: Task,
        current_assignment: Dict[str, List[str]],
        max_candidates_per_species: int = 4
    ) -> List[str]:
        """
        Generates candidate robots for an under-allocated task according to:
        1. Explicit physical capability constraints: x_{ij} = 0 when incapable.
        2. Trait deficit reduction: Candidate MUST possess traits that reduce
           the task's remaining deficit (d_j . q_r > 0).
        3. Workload balancing: Prioritizes least-loaded robots to minimize makespan.
        """
        currently_assigned = current_assignment.get(task.id, [])

        # 1. Compute current trait deficit for this task
        desired = task.get_desired_traits_vector()
        species_index_map = self.fleet.get_species_index_map()
        q_matrix = self.fleet.get_species_trait_matrix()
        num_species = len(species_index_map)

        a_vec = np.zeros(num_species, dtype=np.float64)
        for r_id in currently_assigned:
            if r_id in self.fleet.robots:
                spec_name = self.fleet.robots[r_id].species_name
                if spec_name in species_index_map:
                    a_vec[species_index_map[spec_name]] += 1.0

        available = a_vec @ q_matrix
        deficit = np.maximum(desired - available, 0.0)

        # 2. Filter candidates that satisfy physical constraints AND reduce deficit
        species_candidates: Dict[str, List[Tuple[float, str]]] = {}

        for r_id, robot in self.fleet.robots.items():
            if r_id in currently_assigned:
                continue
            # Hard capability check: x_{ij} = 0 if not eligible
            if not is_robot_eligible_for_task(robot, task):
                continue

            # Trait deficit reduction test: Robot must contribute to remaining deficit
            robot_traits = robot.species.get_trait_vector()
            if np.dot(deficit, robot_traits) <= 1e-4:
                continue

            # Workload calculation: number of tasks already assigned to this robot
            workload = sum(1 for t_robots in current_assignment.values() if r_id in t_robots)

            # Spatial distance heuristic to task initial pose
            dx = robot.x - task.initial_pose[0]
            dy = robot.y - task.initial_pose[1]
            dist = (dx * dx + dy * dy) ** 0.5

            # Priority metric: lower workload first, then closer distance
            priority_score = workload * 1000.0 + dist
            species_candidates.setdefault(robot.species_name, []).append((priority_score, r_id))

        # 3. Select top candidates per species to bound branching factor
        selected_candidates: List[str] = []
        for spec_name, cand_list in species_candidates.items():
            cand_list.sort(key=lambda item: item[0])
            limit = 3 if spec_name == "drone" else max_candidates_per_species
            for _, r_id in cand_list[:limit]:
                selected_candidates.append(r_id)

        return selected_candidates
