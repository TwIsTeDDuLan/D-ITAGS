"""
Task & Schedule Data Models for D-ITAGS.

Defines the fundamental data structures representing:
- `Task`: A warehouse operation with required trait vector Y_j*, duration d_j, poses, and precedence.
- `Schedule`: An optimized temporal schedule sigma containing makespan C(sigma), start times,
  transit durations, and robot execution routes.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np


@dataclass
class Task:
    """
    Represents an atomic warehouse mission (e.g. transport pallet, stack pallet, sort into rack).

    Attributes:
        id (str): Unique task identifier (e.g. 'transport_pallet_0').
        name (str): Descriptive label.
        duration (float): Base execution duration d_j in seconds.
        desired_traits (List[float]): 8-element desired capability requirement vector Y_j*.
        initial_pose (Tuple[float, float, float]): (x, y, yaw) starting location.
        terminal_pose (Tuple[float, float, float]): (x, y, yaw) destination location.
        mp_index (int): 0 for ground navigation, 1 for aerial surveillance.
        assigned_robots (List[str]): Robot IDs allocated to execute this task.
        scheduled_start_time (float): Optimized start timestamp s_j in seconds.
        scheduled_end_time (float): s_j + duration in seconds.
        is_completed (bool): True if task execution has finished.
        is_in_progress (bool): True if assigned robots are currently executing this task.
        task_type (str): Operational role category ('transport', 'stacking', 'sorting').
        release_time (float): Earliest allowable start timestamp (e.g. arrival or disruption time).
        locked_start_time (Optional[float]): Fixed historical/active start time preserved during dynamic repair.
        pallet_id (Optional[str]): Linked physical Pallet ID in simulation.
    """
    id: str
    name: str
    duration: float
    desired_traits: List[float]
    initial_pose: Tuple[float, float, float]
    terminal_pose: Tuple[float, float, float]
    mp_index: int = 0
    assigned_robots: List[str] = field(default_factory=list)
    scheduled_start_time: float = 0.0
    scheduled_end_time: float = 0.0
    is_completed: bool = False
    is_in_progress: bool = False
    task_type: str = ""
    release_time: float = 0.0
    locked_start_time: Optional[float] = None
    pallet_id: Optional[str] = None

    def get_desired_traits_vector(self) -> np.ndarray:
        """
        Returns Y_j* as a 1D NumPy array of shape (8,).

        Returns:
            np.ndarray: Desired trait requirement vector.
        """
        return np.array(self.desired_traits, dtype=np.float64)


@dataclass
class Schedule:
    """
    Complete temporal schedule sigma_N resulting from MILP or heuristic scheduling.

    Attributes:
        makespan (float): Schedule completion time C(sigma_N) = max_j(s_j + d_j).
        task_start_times (Dict[str, float]): Map of task ID to start time s_j in seconds.
        task_end_times (Dict[str, float]): Map of task ID to completion time in seconds.
        robot_routes (Dict[str, List[str]]): Map of robot ID to chronologically ordered task list.
        task_transit_times (Dict[str, Dict[str, float]]): Map of robot_id -> {task_id: transit_sec}.
        is_feasible (bool): True if all precedence and mutex constraints are satisfied.
        solver_status (str): Optimization status ('OPTIMAL', 'TIME_LIMIT', or 'HEURISTIC').
    """
    makespan: float = 0.0
    task_start_times: Dict[str, float] = field(default_factory=dict)
    task_end_times: Dict[str, float] = field(default_factory=dict)
    robot_routes: Dict[str, List[str]] = field(default_factory=dict)
    task_transit_times: Dict[str, Dict[str, float]] = field(default_factory=dict)
    is_feasible: bool = True
    solver_status: str = "OPTIMAL"
