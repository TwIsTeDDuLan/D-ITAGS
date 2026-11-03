"""
Theoretical Makespan Bounds Module for D-ITAGS.

Computes theoretical makespan bounds C_LB and C_UB according to Equation (5) of D-ITAGS:
    C_LB = max_j(d_j)
    C_UB = sum_j(d_j) + 2 * M * (z / w_min)

These bounds are used to normalize schedule makespan into the range [0, 1]
via Normalized Schedule Quality (NSQ) Equation (2).
"""

import math
from typing import List, Tuple
from warehouse_ditags.scheduling.schedule import Task


def compute_makespan_bounds(
    tasks: List[Task],
    map_diagonal: float = 78.102,
    min_speed: float = 1.5
) -> Tuple[float, float]:
    """
    Computes theoretical lower bound C_LB and upper bound C_UB.

    Mathematical Formulation (Equation 5):
    - C_LB = max_{j in T}(d_j): Optimistic lower bound where tasks run in parallel without conflicts.
    - C_UB = sum_{j in T}(d_j) + 2 * M * (z / w_min): Worst-case upper bound where all M tasks
      run sequentially with maximum cross-warehouse transit between consecutive tasks.

    Args:
        tasks: List of active Task instances.
        map_diagonal: Longest straight-line Euclidean distance in meters (sqrt(60^2 + 50^2) = 78.102).
        min_speed: Speed of slowest robot in m/s (1.5 m/s for Forklift).

    Returns:
        Tuple[float, float]: (C_LB, C_UB) in seconds.
    """
    if not tasks:
        return 0.0, 100.0

    durations = [t.duration for t in tasks]
    c_lb = max(durations) if durations else 0.0

    total_duration = sum(durations)
    m = len(tasks)
    max_travel_time = map_diagonal / max(min_speed, 0.1)
    c_ub = total_duration + 2.0 * m * max_travel_time

    # Ensure C_UB is strictly greater than C_LB for numerical stability in NSQ division
    if c_ub <= c_lb:
        c_ub = c_lb + 10.0

    return c_lb, c_ub
