"""
D-ITAGS Mathematical Heuristics Module.

Implements the three core objective heuristics defined in D-ITAGS Sections III & IV:
1. `compute_apr`: Allocation Percentage Remaining (Equation 1)
2. `compute_nsq`: Normalized Schedule Quality (Equation 2)
3. `compute_tetaq`: Total Estimated Task Allocation Quality (Equation 3)
"""

import numpy as np
from typing import List, Dict
from warehouse_ditags.scheduling.schedule import Task, Schedule
from warehouse_ditags.robots.fleet import Fleet


def compute_apr(
    tasks: List[Task],
    assignment: Dict[str, List[str]],
    fleet: Fleet
) -> float:
    """
    Computes Allocation Percentage Remaining (APR) according to Equation (1) of D-ITAGS:

        APR(A_N) = sum_{j=1}^M || max(Y_j* - A_{N,j} Q, 0) ||_1 / sum_{j=1}^M || Y_j* ||_1

    Where:
    - Y_j* is the desired trait vector of task j (1 x K).
    - A_{N,j} is the robot species assignment count vector for task j (1 x S).
    - Q is the species capability matrix (|Species| x |Traits|).
    - max(..., 0) measures the unfulfilled trait deficit.

    Termination Invariant:
        An allocation A_N is complete if and only if APR(A_N) <= 1e-6.

    Args:
        tasks: List of Task instances to evaluate.
        assignment: Mapping of task_id to list of assigned robot IDs.
        fleet: Fleet instance containing active species and Q matrix.

    Returns:
        float: Normalized deficit ratio in range [0.0, 1.0].
    """
    if not tasks:
        return 0.0

    total_desired_norm = 0.0
    total_deficit_norm = 0.0

    species_index_map = fleet.get_species_index_map()
    q_matrix = fleet.get_species_trait_matrix()  # (|Species|, |Traits|)
    num_species = len(species_index_map)

    for task in tasks:
        desired = task.get_desired_traits_vector()
        desired_norm = np.sum(np.abs(desired))
        total_desired_norm += desired_norm

        # Completed or locked in-progress tasks in dynamic scheduling contribute zero deficit
        if getattr(task, "is_completed", False) or getattr(task, "locked_start_time", None) is not None:
            continue

        assigned_robots = assignment.get(task.id, [])
        a_vec = np.zeros(num_species, dtype=np.float64)
        for r_id in assigned_robots:
            if r_id in fleet.robots:
                spec_name = fleet.robots[r_id].species_name
                if spec_name in species_index_map:
                    a_vec[species_index_map[spec_name]] += 1.0

        # Aggregated available traits: A * Q
        available_traits = a_vec @ q_matrix

        # Deficit: max(Y* - available, 0)
        deficit = np.maximum(desired - available_traits, 0.0)
        deficit_norm = np.sum(deficit)
        total_deficit_norm += deficit_norm

    if total_desired_norm < 1e-6:
        return 0.0

    return float(total_deficit_norm / total_desired_norm)


def compute_nsq(
    makespan: float,
    c_lb: float,
    c_ub: float
) -> float:
    """
    Computes Normalized Schedule Quality (NSQ) according to Equation (2) of D-ITAGS:

        NSQ(sigma_N) = clamp((C(sigma_N) - C_LB) / (C_UB - C_LB), 0, 1)

    Normalizes the makespan of schedule sigma_N between the theoretical lower bound C_LB
    and upper bound C_UB (Equation 5). Lower values indicate superior temporal compactness.

    Args:
        makespan: Evaluated schedule completion time C(sigma_N) in seconds.
        c_lb: Theoretical lower bound makespan in seconds.
        c_ub: Theoretical upper bound makespan in seconds.

    Returns:
        float: Normalized scalar in range [0.0, 1.0].
    """
    if c_ub <= c_lb:
        return 0.0
    val = (makespan - c_lb) / (c_ub - c_lb)
    return float(np.clip(val, 0.0, 1.0))


def compute_tetaq(
    apr: float,
    nsq: float,
    alpha: float = 0.3
) -> float:
    """
    Computes Total Estimated Task Allocation Quality (TETAQ) according to Equation (3):

        TETAQ = alpha * APR + (1 - alpha) * NSQ

    Combines trait satisfaction (APR) and temporal efficiency (NSQ) into a single
    scalar cost function that drives priority queue ordering in Greedy Best-First Search.

    Args:
        apr: Allocation Percentage Remaining in [0.0, 1.0].
        nsq: Normalized Schedule Quality in [0.0, 1.0].
        alpha: Weight parameter in [0.0, 1.0] (default 0.3 matching paper).

    Returns:
        float: Priority metric guiding search node expansion (lower is better).
    """
    return float(alpha * apr + (1.0 - alpha) * nsq)
