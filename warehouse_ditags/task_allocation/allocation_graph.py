"""
Allocation Graph & Node Set Management Module for D-ITAGS.

Maintains Open, Closed, and Pruned vertex sets for Greedy Best-First Search
and facilitates rapid targeted repair by enabling node reopening and dynamic pruning
as specified in D-ITAGS Section V (Targeted Repair).
"""

import heapq
from typing import List, Dict, Set, Optional
from warehouse_ditags.task_allocation.allocation_node import AllocationNode


class AllocationGraph:
    """
    Search graph tracking Open, Closed, and Pruned nodes.

    Attributes:
        open_list (List[AllocationNode]): Min-heap priority queue ordered by TETAQ.
        closed_list (Dict[int, AllocationNode]): Expanded nodes keyed by unique node_id.
        pruned_list (Dict[int, AllocationNode]): Nodes invalidated or pruned during targeted repair.
        _node_id_counter (int): Monotonically increasing ID generator.
    """

    def __init__(self):
        """Initializes empty graph sets."""
        self.open_list: List[AllocationNode] = []
        self.closed_list: Dict[int, AllocationNode] = {}
        self.pruned_list: Dict[int, AllocationNode] = {}
        self._node_id_counter: int = 0

    def get_next_node_id(self) -> int:
        """Generates the next unique integer node identifier."""
        self._node_id_counter += 1
        return self._node_id_counter

    def push_open(self, node: AllocationNode) -> None:
        """
        Inserts a node into the open set min-heap.

        Args:
            node: AllocationNode to enqueue.
        """
        if node.node_id == 0:
            node.node_id = self.get_next_node_id()
        heapq.heappush(self.open_list, node)

    def pop_open(self) -> Optional[AllocationNode]:
        """
        Extracts the node with lowest TETAQ from the open set that is neither closed nor pruned.

        Returns:
            Optional[AllocationNode]: Best node, or None if open set is empty.
        """
        while self.open_list:
            node = heapq.heappop(self.open_list)
            if node.node_id not in self.closed_list and node.node_id not in self.pruned_list:
                return node
        return None

    def close_node(self, node: AllocationNode) -> None:
        """
        Marks a node as expanded and moves it to closed set.

        Args:
            node: AllocationNode to close.
        """
        self.closed_list[node.node_id] = node

    def prune_node(self, node: AllocationNode) -> None:
        """
        Marks a node as pruned/invalidated (e.g. references a failed robot).

        Args:
            node: AllocationNode to prune.
        """
        self.pruned_list[node.node_id] = node

    def reopen_node(self, node: AllocationNode) -> None:
        """
        Re-inserts a previously closed or pruned node back into the open set for repair.

        Args:
            node: AllocationNode to revive.
        """
        self.closed_list.pop(node.node_id, None)
        self.pruned_list.pop(node.node_id, None)
        heapq.heappush(self.open_list, node)

    def is_empty(self) -> bool:
        """Returns True if the open queue contains no active nodes."""
        return len(self.open_list) == 0

    def clear(self) -> None:
        """Resets all open, closed, and pruned sets and resets ID counter."""
        self.open_list.clear()
        self.closed_list.clear()
        self.pruned_list.clear()
        self._node_id_counter = 0
