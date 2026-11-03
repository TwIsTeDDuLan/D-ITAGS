"""
Search Node Definition for the D-ITAGS Allocation Graph.

Defines `AllocationNode`, representing a discrete state (A_N, sigma_N)
in the task allocation search space, including heuristics (APR, NSQ, TETAQ)
and min-heap priority comparison logic.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from warehouse_ditags.scheduling.schedule import Schedule


@dataclass
class AllocationNode:
    """
    Search node in the D-ITAGS combinatorial allocation graph.

    Attributes:
        assignment (Dict[str, List[str]]): Mapping of task_id to list of assigned robot IDs.
        schedule (Optional[Schedule]): Temporal schedule sigma_N computed for this allocation.
        apr (float): Allocation Percentage Remaining (Equation 1). 0.0 means complete.
        nsq (float): Normalized Schedule Quality (Equation 2).
        tetaq (float): Total Estimated Task Allocation Quality (Equation 3).
        depth (int): Tree depth from the search root.
        parent (Optional[AllocationNode]): Reference to parent node for path backtracking.
        node_id (int): Unique monotonic sequence integer assigned by AllocationGraph.
    """
    assignment: Dict[str, List[str]] = field(default_factory=dict)
    schedule: Optional[Schedule] = None
    apr: float = 1.0
    nsq: float = 1.0
    tetaq: float = 1.0
    depth: int = 0
    parent: Optional['AllocationNode'] = None
    node_id: int = 0

    def is_complete_allocation(self) -> bool:
        """
        Determines whether all required task traits are fully satisfied.

        Returns:
            bool: True if APR <= 1e-6 (all task deficits resolved).
        """
        return self.apr <= 1e-6

    def __lt__(self, other: 'AllocationNode') -> bool:
        """
        Defines strict weak ordering for min-heap priority queue (heapq).

        Priority criteria:
        1. Primary: Lower TETAQ is expanded first.
        2. Secondary: Lower APR as tie-breaker.
        3. Tertiary: FIFO order based on node_id.

        Args:
            other: Comparative AllocationNode.

        Returns:
            bool: True if self has higher priority (lower metric) than other.
        """
        if abs(self.tetaq - other.tetaq) > 1e-6:
            return self.tetaq < other.tetaq
        if abs(self.apr - other.apr) > 1e-6:
            return self.apr < other.apr
        return self.node_id < other.node_id
