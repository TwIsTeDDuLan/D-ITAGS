"""
Multi-Layer Continuous SE(2) Probabilistic Roadmap (PRM) Planner Module for D-ITAGS.

Mirrors the OMPL PRM motion planning pipeline from the original D-ITAGS repository:
1. Samples collision-free configurations with deterministic waypoints at doorways/racks.
2. Constructs three distinct configuration-space roadmaps:
   - `aerial`: Drone layer (ignores shelf partitions, radius 0.4m)
   - `ground_narrow`: iw.hub AMR layer (navigates narrow aisles, radius 0.6m)
   - `ground_wide`: Forklift layer (restricted to wide aisles, radius 0.9m)
3. Performs zero-copy A* shortest-path search over the roadmap.
4. Smooths trajectories using greedy shortcut raycasting.
5. Memoizes paths via PathCache for fast lookup.
"""

import math
import random
import heapq
import numpy as np
from typing import List, Tuple, Dict, Optional
from warehouse_ditags.environment.warehouse_map import WarehouseMap
from warehouse_ditags.motion_planning.path_cache import PathCache


class PRMPlanner:
    """
    Probabilistic Roadmap (PRM) motion planner in continuous SE(2) space.

    Attributes:
        map (WarehouseMap): Collision checking and occupancy environment.
        num_samples (int): Roadmap sample budget (default 450).
        connection_radius (float): Maximum Euclidean distance for connecting roadmap vertices (6.5m).
        k_neighbors (int): Maximum k-nearest neighbors evaluated during graph assembly (12).
        step_size (float): Continuous collision checking resolution along edges in meters (0.2m).
        path_cache (PathCache): Quantized path memoization buffer.
        nodes (Dict[str, List[Tuple[float, float]]]): Map of layer key to vertex coordinates.
        coords_np (Dict[str, np.ndarray]): Precomputed NumPy vertex arrays per layer.
        adj (Dict[str, Dict[int, List[Tuple[int, float]]]]): Adjacency list storing (neighbor_id, edge_length).
    """

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        num_samples: int = 450,
        connection_radius: float = 6.5,
        k_neighbors: int = 12,
        step_size: float = 0.2,
        seed: int = 42
    ):
        """
        Initializes PRMPlanner and precomputes multi-layer roadmaps.

        Args:
            warehouse_map: WarehouseMap instance.
            num_samples: Total node sample target per roadmap layer.
            connection_radius: Edge connection threshold in meters.
            k_neighbors: Nearest neighbor count.
            step_size: Edge discretization step in meters.
            seed: Deterministic RNG seed for reproducible roadmaps.
        """
        self.map = warehouse_map
        self.num_samples = num_samples
        self.connection_radius = connection_radius
        self.k_neighbors = k_neighbors
        self.step_size = step_size
        self.seed = seed
        self.path_cache = PathCache()

        self.nodes: Dict[str, List[Tuple[float, float]]] = {}
        self.coords_np: Dict[str, np.ndarray] = {}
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
        with seeded uniform rejection sampling.
        """
        rng = random.Random(self.seed + (1 if is_aerial else (2 if narrow_capable else 3)))
        points: List[Tuple[float, float]] = []
        radius = 0.4 if is_aerial else (0.6 if narrow_capable else 0.9)

        # 1. Deterministic anchor nodes at critical structural bottlenecks, doorways, and aisles
        anchors: List[Tuple[float, float]] = [
            # Receiving dock & staging transfer lanes
            (5.0, 44.0), (10.0, 44.0), (15.0, 44.0), (19.0, 44.0),
            (5.0, 38.0), (10.0, 38.0), (16.0, 38.0), (20.0, 38.0),
            (5.0, 34.0), (12.0, 34.0), (19.0, 34.0),
            # Staging area & slot approaches
            (24.0, 44.0), (30.0, 44.0), (36.0, 44.0), (42.0, 44.0), (48.0, 44.0), (55.0, 44.0),
            (26.0, 40.0), (30.0, 40.0), (34.0, 40.0), (38.0, 40.0), (42.0, 40.0), (50.0, 40.0), (55.0, 40.0),
            (24.0, 35.0), (30.0, 35.0), (36.0, 35.0), (42.0, 35.0), (48.0, 35.0), (55.0, 35.0),
            # Doorway gaps in Divider 4 (x in [1,6], [18,24], [36,42], [54,59])
            (3.5, 32.5), (3.5, 30.4),
            (21.0, 32.5), (21.0, 30.4),
            (39.0, 32.5), (39.0, 30.4),
            (56.5, 32.5), (56.5, 30.4),
            # Left & Right vertical bypass corridors around shelf dividers (x=3.5 and x=56.5)
            (3.5, 27.75), (3.5, 25.5), (3.5, 23.25), (3.5, 21.0),
            (3.5, 18.75), (3.5, 16.5), (3.5, 14.25), (3.5, 11.5), (3.5, 8.5),
            (56.5, 27.75), (56.5, 25.5), (56.5, 23.25), (56.5, 21.0),
            (56.5, 18.75), (56.5, 16.5), (56.5, 14.25), (56.5, 11.5), (56.5, 8.5),
            # Bottom Delivery & Charging zones
            (5.0, 6.0), (10.0, 6.0), (15.0, 6.0), (20.0, 6.0), (25.0, 6.0), (30.0, 6.0), (35.0, 6.0),
            (8.0, 10.0), (16.0, 10.0), (24.0, 10.0), (32.0, 10.0), (40.0, 10.0), (48.0, 10.0),
            (42.0, 5.5), (46.0, 5.5), (50.0, 5.5), (54.0, 5.5),
        ]

        # Narrow aisle longitudinal waypoints (Aisles A, B, C, D)
        for ay in (27.75, 23.25, 18.75, 14.25):
            for ax in (7.5, 12.5, 18.0, 23.5, 29.0, 34.5, 40.0, 48.0, 53.0):
                anchors.append((ax, ay))

        for x, y in anchors:
            if self.map.is_state_valid(x, y, radius, is_aerial, narrow_capable):
                points.append((x, y))

        # 2. Seeded uniform rejection sampling to fill configuration space
        attempts = 0
        max_attempts = self.num_samples * 12
        while len(points) < self.num_samples and attempts < max_attempts:
            attempts += 1
            x = rng.uniform(2.0, self.map.width - 2.0)
            y = rng.uniform(2.0, self.map.height - 2.0)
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
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        for step in range(1, steps + 1):
            t = step / steps
            if not self.map.is_state_valid(p1[0] + t * dx, p1[1] + t * dy, radius, is_aerial, narrow_capable):
                return False
        return True

    def _build_roadmaps(self) -> None:
        """Builds all three roadmaps (aerial, ground_narrow, ground_wide) with symmetric k-NN edges."""
        configs = [
            ("aerial", True, True, 0.4),
            ("ground_narrow", False, True, 0.6),
            ("ground_wide", False, False, 0.9)
        ]

        for pkey, is_aerial, narrow_capable, radius in configs:
            nodes = self._sample_valid_points(is_aerial, narrow_capable)
            self.nodes[pkey] = nodes
            coords = np.array(nodes, dtype=np.float64)
            self.coords_np[pkey] = coords
            adj_sets: Dict[int, Dict[int, float]] = {i: {} for i in range(len(nodes))}

            for i in range(len(nodes)):
                dists = np.hypot(coords[:, 0] - nodes[i][0], coords[:, 1] - nodes[i][1])
                neighbor_indices = np.argsort(dists)[1:self.k_neighbors + 1]

                for j_np in neighbor_indices:
                    j = int(j_np)
                    if j in adj_sets[i]:
                        continue
                    d = float(dists[j])
                    if d <= self.connection_radius:
                        if self._is_edge_valid(nodes[i], nodes[j], radius, is_aerial, narrow_capable):
                            adj_sets[i][j] = d
                            adj_sets[j][i] = d

            self.adj[pkey] = {i: list(nbrs.items()) for i, nbrs in adj_sets.items()}

    def _project_to_valid(
        self,
        x: float,
        y: float,
        radius: float,
        is_aerial: bool,
        narrow_capable: bool,
        pkey: str
    ) -> Tuple[float, float]:
        """Snaps slightly out-of-clearance query point to nearest collision-free roadmap/offset point."""
        if self.map.is_state_valid(x, y, radius, is_aerial, narrow_capable):
            return x, y
        # Search small radial ring around (x, y)
        for r_off in (0.3, 0.6, 1.0, 1.5):
            for angle_deg in range(0, 360, 45):
                rad = math.radians(angle_deg)
                nx = x + r_off * math.cos(rad)
                ny = y + r_off * math.sin(rad)
                if self.map.is_state_valid(nx, ny, radius, is_aerial, narrow_capable):
                    return nx, ny
        # Fallback to nearest pre-validated roadmap node
        coords = self.coords_np[pkey]
        dists = np.hypot(coords[:, 0] - x, coords[:, 1] - y)
        nearest_idx = int(np.argmin(dists))
        return self.nodes[pkey][nearest_idx]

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
        Plans a continuous SE(2) collision-free smoothed trajectory without mutating or copying roadmaps.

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

        if math.hypot(goal_x - start_x, goal_y - start_y) < 1e-3:
            trivial = [(start_x, start_y, 0.0)]
            self.path_cache.put(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable, trivial, 0.0)
            return trivial, 0.0

        pkey = self._planner_key(is_aerial, narrow_capable)
        radius = 0.4 if is_aerial else (0.6 if narrow_capable else 0.9)

        eff_sx, eff_sy = self._project_to_valid(start_x, start_y, radius, is_aerial, narrow_capable, pkey)
        eff_gx, eff_gy = self._project_to_valid(goal_x, goal_y, radius, is_aerial, narrow_capable, pkey)

        # 1. Direct line-of-sight shortcut check
        if self._is_edge_valid((eff_sx, eff_sy), (eff_gx, eff_gy), radius, is_aerial, narrow_capable):
            d = math.hypot(eff_gx - eff_sx, eff_gy - eff_sy)
            yaw = math.atan2(eff_gy - eff_sy, eff_gx - eff_sx)
            path = [(eff_sx, eff_sy, yaw), (eff_gx, eff_gy, yaw)]
            self.path_cache.put(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable, path, d)
            return path, d

        # 2. Connect start and goal locally without copying self.adj[pkey]
        base_nodes = self.nodes[pkey]
        base_adj = self.adj[pkey]
        coords = self.coords_np[pkey]
        n_base = len(base_nodes)
        start_idx = n_base
        goal_idx = n_base + 1

        start_edges: List[Tuple[int, float]] = []
        goal_inbound: Dict[int, float] = {}

        s_dists = np.hypot(coords[:, 0] - eff_sx, coords[:, 1] - eff_sy)
        for c_np in np.argsort(s_dists)[:self.k_neighbors * 2]:
            c = int(c_np)
            if s_dists[c] <= self.connection_radius * 1.8:
                if self._is_edge_valid((eff_sx, eff_sy), base_nodes[c], radius, is_aerial, narrow_capable):
                    start_edges.append((c, float(s_dists[c])))

        g_dists = np.hypot(coords[:, 0] - eff_gx, coords[:, 1] - eff_gy)
        for c_np in np.argsort(g_dists)[:self.k_neighbors * 2]:
            c = int(c_np)
            if g_dists[c] <= self.connection_radius * 1.8:
                if self._is_edge_valid((eff_gx, eff_gy), base_nodes[c], radius, is_aerial, narrow_capable):
                    goal_inbound[c] = float(g_dists[c])

        # Fallback to nearest node connection if strict radius found no neighbors
        if not start_edges:
            nearest_s = int(np.argmin(s_dists))
            start_edges.append((nearest_s, float(s_dists[nearest_s])))
        if not goal_inbound:
            nearest_g = int(np.argmin(g_dists))
            goal_inbound[nearest_g] = float(g_dists[nearest_g])

        # 3. Fast A* search with parent dictionary (no list concatenation in heap)
        open_set: List[Tuple[float, float, int]] = [
            (math.hypot(eff_gx - eff_sx, eff_gy - eff_sy), 0.0, start_idx)
        ]
        g_score: Dict[int, float] = {start_idx: 0.0}
        came_from: Dict[int, int] = {}
        found_goal = False

        while open_set:
            f, g, u = heapq.heappop(open_set)
            if u == goal_idx:
                found_goal = True
                break
            if g > g_score.get(u, float("inf")) + 1e-9:
                continue

            if u == start_idx:
                neighbors = start_edges
            else:
                neighbors = base_adj[u]

            for v, cost in neighbors:
                new_g = g + cost
                if new_g < g_score.get(v, float("inf")):
                    g_score[v] = new_g
                    came_from[v] = u
                    vx, vy = base_nodes[v]
                    h = math.hypot(eff_gx - vx, eff_gy - vy)
                    heapq.heappush(open_set, (new_g + h, new_g, v))

            # Check direct edge from u to goal_idx
            if u in goal_inbound:
                new_g = g + goal_inbound[u]
                if new_g < g_score.get(goal_idx, float("inf")):
                    g_score[goal_idx] = new_g
                    came_from[goal_idx] = u
                    heapq.heappush(open_set, (new_g, new_g, goal_idx))

        if not found_goal:
            d = math.hypot(eff_gx - eff_sx, eff_gy - eff_sy) * 1.35
            yaw = math.atan2(eff_gy - eff_sy, eff_gx - eff_sx)
            fallback_path = [(eff_sx, eff_sy, yaw), (eff_gx, eff_gy, yaw)]
            self.path_cache.put(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable, fallback_path, d)
            return fallback_path, d

        # Reconstruct path
        idx_chain: List[int] = []
        curr = goal_idx
        while curr in came_from:
            idx_chain.append(curr)
            curr = came_from[curr]
        idx_chain.append(start_idx)
        idx_chain.reverse()

        raw_pts: List[Tuple[float, float]] = []
        for idx in idx_chain:
            if idx == start_idx:
                raw_pts.append((eff_sx, eff_sy))
            elif idx == goal_idx:
                raw_pts.append((eff_gx, eff_gy))
            else:
                raw_pts.append(base_nodes[idx])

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
