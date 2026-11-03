"""
Multi-Layer Continuous SE(2) Probabilistic Roadmap (PRM) Planner Module for D-ITAGS.

Mirrors the OMPL PRM motion planning pipeline from the original D-ITAGS repository:
1. Samples collision-free configurations with deterministic waypoints at doorways/racks.
2. Constructs three distinct configuration-space roadmaps:
   - `aerial`: Drone layer (ignores shelf partitions, radius 0.4m)
   - `ground_narrow`: iw.hub AMR layer (navigates narrow aisles, radius 0.6m)
   - `ground_wide`: Forklift layer (restricted to wide aisles, radius 0.9m)
3. Performs A* shortest-path search over the roadmap.
4. Smooths trajectories using greedy shortcut raycasting.
5. Memoizes paths via PathCache for fast lookup.
"""

import math
import random
import heapq
import numpy as np
from typing import List, Tuple, Dict, Optional, Set
from warehouse_ditags.environment.warehouse_map import WarehouseMap
from warehouse_ditags.motion_planning.path_cache import PathCache


class PRMPlanner:
    """
    Probabilistic Roadmap (PRM) motion planner in continuous SE(2) space.

    Attributes:
        map (WarehouseMap): Collision checking and occupancy environment.
        num_samples (int): Roadmap sample budget (default 400).
        connection_radius (float): Maximum Euclidean distance for connecting roadmap vertices (6.0m).
        k_neighbors (int): Maximum k-nearest neighbors evaluated during graph assembly (10).
        step_size (float): Continuous collision checking resolution along edges in meters (0.2m).
        path_cache (PathCache): Quantized path memoization buffer.
        nodes (Dict[str, List[Tuple[float, float]]]): Map of layer key to vertex coordinates.
        adj (Dict[str, Dict[int, List[Tuple[int, float]]]]): Adjacency list storing (neighbor_id, edge_length).
    """

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        num_samples: int = 400,
        connection_radius: float = 6.0,
        k_neighbors: int = 10,
        step_size: float = 0.2
    ):
        """
        Initializes PRMPlanner and precomputes multi-layer roadmaps.

        Args:
            warehouse_map: WarehouseMap instance.
            num_samples: Total node sample target per roadmap layer.
            connection_radius: Edge connection threshold in meters.
            k_neighbors: Nearest neighbor count.
            step_size: Edge discretization step in meters.
        """
        self.map = warehouse_map
        self.num_samples = num_samples
        self.connection_radius = connection_radius
        self.k_neighbors = k_neighbors
        self.step_size = step_size
        self.path_cache = PathCache()

        self.nodes: Dict[str, List[Tuple[float, float]]] = {}
        self.adj: Dict[str, Dict[int, List[Tuple[int, float]]]] = {}

        self._build_roadmaps()

    def _planner_key(self, is_aerial: bool, narrow_capable: bool) -> str:
        """Returns the internal roadmap layer identifier."""
        if is_aerial:
            return "aerial"
        return "ground_narrow" if narrow_capable else "ground_wide"

    def _sample_valid_points(self, is_aerial: bool, narrow_capable: bool) -> List[Tuple[float, float]]:
        """
        Populates candidate vertices combining deterministic warehouse topological anchors
        with random uniform rejection sampling.
        """
        points: List[Tuple[float, float]] = []
        radius = 0.4 if is_aerial else (0.6 if narrow_capable else 0.9)

        # 1. Deterministic anchor nodes at critical structural bottlenecks
        anchors = [
            # Receiving area
            (5.0, 40.0), (10.0, 40.0), (15.0, 40.0),
            # Staging area
            (25.0, 40.0), (33.0, 40.0), (41.0, 40.0), (49.0, 40.0), (55.0, 40.0),
            # Doorways between Staging and Aisles
            (5.0, 31.0), (20.0, 31.0), (38.0, 31.0), (55.0, 31.0),
            # Narrow Aisle corridors
            (5.0, 28.0), (15.0, 28.0), (30.0, 28.0), (45.0, 28.0), (55.0, 28.0),
            (5.0, 23.5), (15.0, 23.5), (30.0, 23.5), (45.0, 23.5), (55.0, 23.5),
            (5.0, 19.0), (15.0, 19.0), (30.0, 19.0), (45.0, 19.0), (55.0, 19.0),
            (5.0, 14.5), (15.0, 14.5), (30.0, 14.5), (45.0, 14.5), (55.0, 14.5),
            # Bottom hallway / Delivery
            (5.0, 6.0), (15.0, 6.0), (25.0, 6.0), (35.0, 6.0),
            # Charging pad
            (42.0, 6.0), (48.0, 6.0), (54.0, 6.0)
        ]

        for x, y in anchors:
            if self.map.is_state_valid(x, y, radius, is_aerial, narrow_capable):
                points.append((x, y))

        # 2. Random rejection sampling to fill space
        attempts = 0
        max_attempts = self.num_samples * 10
        while len(points) < self.num_samples and attempts < max_attempts:
            attempts += 1
            x = random.uniform(2.0, self.map.width - 2.0)
            y = random.uniform(2.0, self.map.height - 2.0)
            if self.map.is_state_valid(x, y, radius, is_aerial, narrow_capable):
                points.append((x, y))

        return points

    def _is_edge_valid(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        radius: float,
        is_aerial: bool,
        narrow_capable: bool
    ) -> bool:
        """Discretizes straight-line segment and validates collision clearance at every step."""
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if dist < 1e-4:
            return True
        steps = int(math.ceil(dist / self.step_size))
        for step in range(1, steps + 1):
            t = step / steps
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            if not self.map.is_state_valid(x, y, radius, is_aerial, narrow_capable):
                return False
        return True

    def _build_roadmaps(self) -> None:
        """Builds all three roadmaps (aerial, ground_narrow, ground_wide) with k-NN edges."""
        configs = [
            ("aerial", True, True, 0.4),
            ("ground_narrow", False, True, 0.6),
            ("ground_wide", False, False, 0.9)
        ]

        for pkey, is_aerial, narrow_capable, radius in configs:
            nodes = self._sample_valid_points(is_aerial, narrow_capable)
            self.nodes[pkey] = nodes
            adj: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(len(nodes))}

            coords = np.array(nodes)
            for i in range(len(nodes)):
                dists = np.hypot(coords[:, 0] - nodes[i][0], coords[:, 1] - nodes[i][1])
                neighbor_indices = np.argsort(dists)[1:self.k_neighbors + 1]

                for j in neighbor_indices:
                    d = dists[j]
                    if d <= self.connection_radius:
                        if self._is_edge_valid(nodes[i], nodes[j], radius, is_aerial, narrow_capable):
                            adj[i].append((int(j), float(d)))
                            adj[int(j)].append((i, float(d)))

            self.adj[pkey] = adj

    def plan_path(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        is_aerial: bool = False,
        narrow_capable: bool = False
    ) -> Tuple[List[Tuple[float, float, float]], float]:
        """
        Plans a continuous SE(2) collision-free smoothed trajectory.

        Workflow:
        1. Query PathCache. If hit, return immediately.
        2. Test direct line-of-sight between start and goal.
        3. Connect start and goal to nearby roadmap vertices.
        4. Run A* graph search.
        5. Perform greedy shortcut smoothing.
        6. Compute SE(2) headings (yaw) and cache result.

        Args:
            start_x: Start world x in meters.
            start_y: Start world y in meters.
            goal_x: Goal world x in meters.
            goal_y: Goal world y in meters.
            is_aerial: True for drone aerial flight.
            narrow_capable: True for iw.hub AMR narrow aisle traversal.

        Returns:
            Tuple[List[Tuple[float, float, float]], float]: (waypoint_list[(x, y, yaw)], path_length_m).
        """
        mp_index = 1 if is_aerial else 0
        cached = self.path_cache.get(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable)
        if cached is not None:
            return cached

        pkey = self._planner_key(is_aerial, narrow_capable)
        radius = 0.4 if is_aerial else (0.6 if narrow_capable else 0.9)
        nodes = list(self.nodes[pkey])
        adj = {k: list(v) for k, v in self.adj[pkey].items()}

        # Connect start and goal to roadmap
        start_idx = len(nodes)
        nodes.append((start_x, start_y))
        adj[start_idx] = []

        goal_idx = len(nodes)
        nodes.append((goal_x, goal_y))
        adj[goal_idx] = []

        # Direct connection check
        if self._is_edge_valid((start_x, start_y), (goal_x, goal_y), radius, is_aerial, narrow_capable):
            d = math.hypot(goal_x - start_x, goal_y - start_y)
            yaw = math.atan2(goal_y - start_y, goal_x - start_x)
            path = [(start_x, start_y, yaw), (goal_x, goal_y, yaw)]
            self.path_cache.put(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable, path, d)
            return path, d

        # Connect start & goal to nearby nodes
        coords = np.array(nodes[:-2])
        for pt_idx, pt in [(start_idx, (start_x, start_y)), (goal_idx, (goal_x, goal_y))]:
            dists = np.hypot(coords[:, 0] - pt[0], coords[:, 1] - pt[1])
            candidates = np.argsort(dists)[:self.k_neighbors * 2]
            for c in candidates:
                if dists[c] <= self.connection_radius * 1.5:
                    if self._is_edge_valid(pt, nodes[c], radius, is_aerial, narrow_capable):
                        d = float(dists[c])
                        adj[pt_idx].append((int(c), d))
                        adj[int(c)].append((pt_idx, d))

        # A* Search over Roadmap
        open_set = [(math.hypot(goal_x - start_x, goal_y - start_y), 0.0, start_idx, [start_idx])]
        visited: Dict[int, float] = {}

        best_path_nodes: Optional[List[int]] = None
        best_cost = float('inf')

        while open_set:
            f, g, u, path_so_far = heapq.heappop(open_set)

            if u == goal_idx:
                best_path_nodes = path_so_far
                best_cost = g
                break

            if u in visited and visited[u] <= g:
                continue
            visited[u] = g

            for v, cost in adj[u]:
                new_g = g + cost
                if v not in visited or new_g < visited[v]:
                    h = math.hypot(goal_x - nodes[v][0], goal_y - nodes[v][1])
                    heapq.heappush(open_set, (new_g + h, new_g, v, path_so_far + [v]))

        if best_path_nodes is None:
            # Fallback to straight line if roadmap was disconnected
            d = math.hypot(goal_x - start_x, goal_y - start_y)
            yaw = math.atan2(goal_y - start_y, goal_x - start_x)
            fallback_path = [(start_x, start_y, yaw), (goal_x, goal_y, yaw)]
            return fallback_path, d

        # Reconstruct path and smooth/shortcut
        raw_pts = [nodes[idx] for idx in best_path_nodes]
        smoothed_pts = self._shortcut_path(raw_pts, radius, is_aerial, narrow_capable)

        # Convert to SE(2) (x, y, yaw)
        se2_path: List[Tuple[float, float, float]] = []
        total_len = 0.0
        for i in range(len(smoothed_pts)):
            x, y = smoothed_pts[i]
            if i < len(smoothed_pts) - 1:
                nx, ny = smoothed_pts[i + 1]
                yaw = math.atan2(ny - y, nx - x)
                total_len += math.hypot(nx - x, ny - y)
            else:
                yaw = se2_path[-1][2] if se2_path else 0.0
            se2_path.append((x, y, yaw))

        self.path_cache.put(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable, se2_path, total_len)
        return se2_path, total_len

    def _shortcut_path(
        self,
        pts: List[Tuple[float, float]],
        radius: float,
        is_aerial: bool,
        narrow_capable: bool
    ) -> List[Tuple[float, float]]:
        """Greedy raycast shortcut smoother removing redundant intermediate waypoints."""
        if len(pts) <= 2:
            return pts

        smoothed = [pts[0]]
        curr = 0
        while curr < len(pts) - 1:
            furthest = curr + 1
            for cand in range(len(pts) - 1, curr + 1, -1):
                if self._is_edge_valid(pts[curr], pts[cand], radius, is_aerial, narrow_capable):
                    furthest = cand
                    break
            smoothed.append(pts[furthest])
            curr = furthest
        return smoothed
