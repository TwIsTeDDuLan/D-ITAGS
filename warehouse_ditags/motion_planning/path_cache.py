"""
Quantized SE(2) Path Memoization Cache Module for D-ITAGS.

Provides fast spatial hash lookup of previously planned continuous SE(2) paths
between warehouse waypoints. Reduces repetitive motion planning overhead
during the combinatorial task allocation search.
"""

from typing import Dict, Tuple, List, Optional
import math


class PathCache:
    """
    Quantized memoization cache for continuous SE(2) motion trajectories.

    Rounds coordinates to a spatial grid increment (default 0.2m) to yield
    high cache hit rates for recurring pickup, dropoff, and charging transitions.

    Attributes:
        quantize_res (float): Spatial quantization resolution in meters (0.2).
        _cache (Dict): Hash map storing key -> (path_waypoints, path_length_meters).
    """

    def __init__(self, quantize_res: float = 0.2):
        """
        Initializes PathCache with given quantization grid resolution.

        Args:
            quantize_res: Float spatial binning size in meters.
        """
        self.quantize_res = quantize_res
        self._cache: Dict[Tuple, Tuple[List[Tuple[float, float, float]], float]] = {}

    def _make_key(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        mp_index: int,
        narrow_capable: bool
    ) -> Tuple[float, float, float, float, int, bool]:
        """Quantizes continuous start/goal coordinates into a hashable cache key."""
        sx = round(start_x / self.quantize_res) * self.quantize_res
        sy = round(start_y / self.quantize_res) * self.quantize_res
        gx = round(goal_x / self.quantize_res) * self.quantize_res
        gy = round(goal_y / self.quantize_res) * self.quantize_res
        return (sx, sy, gx, gy, mp_index, narrow_capable)

    def get(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        mp_index: int,
        narrow_capable: bool
    ) -> Optional[Tuple[List[Tuple[float, float, float]], float]]:
        """
        Retrieves a cached path and distance if available.

        Args:
            start_x: Start world x-coordinate in meters.
            start_y: Start world y-coordinate in meters.
            goal_x: Goal world x-coordinate in meters.
            goal_y: Goal world y-coordinate in meters.
            mp_index: 0 for ground roadmap, 1 for aerial roadmap.
            narrow_capable: True if robot can navigate narrow aisles.

        Returns:
            Optional[Tuple]: (path, path_length) if found in cache, else None.
        """
        key = self._make_key(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable)
        return self._cache.get(key)

    def put(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        mp_index: int,
        narrow_capable: bool,
        path: List[Tuple[float, float, float]],
        length: float
    ) -> None:
        """
        Stores a computed path and distance into the cache.

        Args:
            start_x: Start world x-coordinate in meters.
            start_y: Start world y-coordinate in meters.
            goal_x: Goal world x-coordinate in meters.
            goal_y: Goal world y-coordinate in meters.
            mp_index: 0 for ground roadmap, 1 for aerial roadmap.
            narrow_capable: True if robot can navigate narrow aisles.
            path: List of (x, y, yaw) SE(2) waypoints.
            length: Cumulative trajectory distance in meters.
        """
        key = self._make_key(start_x, start_y, goal_x, goal_y, mp_index, narrow_capable)
        self._cache[key] = (path, length)

    def clear(self) -> None:
        """Flushes all cached trajectories from memory."""
        self._cache.clear()
