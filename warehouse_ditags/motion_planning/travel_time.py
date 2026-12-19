"""
Robot Travel Time Estimation Module for D-ITAGS.

Computes transition transit times tau_ij(r) and tau_init(r, j) used directly
in the MILP makespan scheduler constraints (Equation 4).
Supports both fast Euclidean lower bounds and exact PRM collision-free travel times.
"""

import math
from typing import Tuple, Optional
from warehouse_ditags.robots.species import Species
from warehouse_ditags.motion_planning.prm_planner import PRMPlanner


def compute_euclidean_travel_time(
    start_pose: Tuple[float, float, float],
    goal_pose: Tuple[float, float, float],
    speed: float
) -> float:
    """
    Computes optimistic Euclidean straight-line travel time lower bound.

    tau_LB = ||p_goal - p_start||_2 / v_max

    Args:
        start_pose: (x, y, yaw) initial pose in meters and radians.
        goal_pose: (x, y, yaw) destination pose.
        speed: Linear velocity in m/s.

    Returns:
        float: Optimistic transit duration in seconds.
    """
    dist = math.hypot(goal_pose[0] - start_pose[0], goal_pose[1] - start_pose[1])
    return dist / max(speed, 0.1)


def compute_prm_travel_time(
    prm_planner: PRMPlanner,
    start_pose: Tuple[float, float, float],
    goal_pose: Tuple[float, float, float],
    species: Species,
    speed_override: Optional[float] = None
) -> Tuple[float, float]:
    """
    Computes exact collision-free travel time and path length using the PRM roadmap.

    tau = L_PRM / v_effective

    Args:
        prm_planner: PRMPlanner instance holding precomputed roadmaps.
        start_pose: (x, y, yaw) initial configuration.
        goal_pose: (x, y, yaw) target configuration.
        species: Robot species definition determining aerial vs ground layer and nominal speed.
        speed_override: Optional per-robot effective speed (accounts for degradation).

    Returns:
        Tuple[float, float]: (travel_time_seconds, path_distance_meters).
    """
    is_aerial = species.traits[0] > 0.5
    narrow_capable = species.traits[6] > 0.5
    _, path_len = prm_planner.plan_path(
        start_x=start_pose[0],
        start_y=start_pose[1],
        goal_x=goal_pose[0],
        goal_y=goal_pose[1],
        is_aerial=is_aerial,
        narrow_capable=narrow_capable
    )
    eff_speed = speed_override if speed_override is not None else species.speed
    travel_time = path_len / max(eff_speed, 0.1)
    return travel_time, path_len
