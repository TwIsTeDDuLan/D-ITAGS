"""
Continuous SE(2) Warehouse Map & Occupancy Grid Module for D-ITAGS.

Maintains dual occupancy grids:
1. `ground_grid`: Ground layer containing perimeter walls, columns, and narrow aisle shelf dividers.
2. `aerial_grid`: Aerial layer containing perimeter walls and structural support columns.

Provides coordinate conversions between continuous world space (meters) and discrete grid cells,
along with radius-expanded collision checking.
"""

import os
import math
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
from warehouse_ditags.environment.zone import Zone, ZoneType, create_standard_warehouse_zones
from warehouse_ditags.environment.pallet import StagingSlot


class WarehouseMap:
    """
    Continuous SE(2) Warehouse Map with occupancy grid for collision checking.

    Dimensions: 60.0m x 50.0m.
    Resolution: 0.2m per cell -> 300 x 250 grid.

    Attributes:
        width (float): Warehouse width along X axis in meters (60.0).
        height (float): Warehouse depth along Y axis in meters (50.0).
        resolution (float): Meters per grid cell (0.2).
        grid_width (int): Grid column count (300).
        grid_height (int): Grid row count (250).
        origin (Tuple[float, float]): (x, y) coordinates of grid cell (0, 0).
        ground_grid (np.ndarray): 2D uint8 array for ground robot collision checking (255=free, 0=occupied).
        aerial_grid (np.ndarray): 2D uint8 array for drone flight collision checking.
        zones (List[Zone]): Semantic operational regions.
        staging_slots (List[StagingSlot]): Designated pallet buffer slots in Staging Area.
        columns (List[Tuple[float, float, float]]): (x, y, radius) of structural columns.
    """

    def __init__(self, width: float = 60.0, height: float = 50.0, resolution: float = 0.2):
        """
        Initializes map geometry, zones, staging slots, and renders obstacle grids.

        Args:
            width: Width in meters (default 60.0).
            height: Height in meters (default 50.0).
            resolution: Grid resolution in meters/cell (default 0.2).
        """
        self.width = width
        self.height = height
        self.resolution = resolution
        self.grid_width = int(round(width / resolution))
        self.grid_height = int(round(height / resolution))
        self.origin = (0.0, 0.0)

        # 255 = free (white), 0 = occupied (black)
        self.ground_grid = np.full((self.grid_height, self.grid_width), 255, dtype=np.uint8)
        self.aerial_grid = np.full((self.grid_height, self.grid_width), 255, dtype=np.uint8)

        # Zones and staging slots
        self.zones = create_standard_warehouse_zones()
        self.staging_slots: List[StagingSlot] = [
            StagingSlot(slot_id=f"slot_{i}", x=26.0 + i * 8.0, y=40.0)
            for i in range(4)
        ]

        # Structural support columns: (x, y, radius)
        self.columns = [
            (15.0, 20.0, 0.6),
            (45.0, 20.0, 0.6),
            (15.0, 40.0, 0.6),
            (45.0, 40.0, 0.6)
        ]

        self._build_maps()

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """
        Transforms continuous world coordinates (meters) to discrete grid indices.

        Args:
            x: World x-coordinate in meters.
            y: World y-coordinate in meters.

        Returns:
            Tuple[int, int]: (grid_x, grid_y) indices.
        """
        gx = int(round((x - self.origin[0]) / self.resolution))
        gy = int(round((y - self.origin[1]) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """
        Transforms discrete grid indices to continuous world coordinates (meters).

        Args:
            gx: Grid column index.
            gy: Grid row index.

        Returns:
            Tuple[float, float]: Continuous (x, y) in meters.
        """
        x = gx * self.resolution + self.origin[0]
        y = gy * self.resolution + self.origin[1]
        return x, y

    def _draw_box(self, grid: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float, val: int = 0) -> None:
        """Rasterizes an axis-aligned bounding box into the given grid."""
        gx1, gy1 = self.world_to_grid(x_min, y_min)
        gx2, gy2 = self.world_to_grid(x_max, y_max)
        gx1, gx2 = max(0, min(gx1, gx2)), min(self.grid_width - 1, max(gx1, gx2))
        gy1, gy2 = max(0, min(gy1, gy2)), min(self.grid_height - 1, max(gy1, gy2))
        grid[gy1:gy2 + 1, gx1:gx2 + 1] = val

    def _draw_circle(self, grid: np.ndarray, cx: float, cy: float, radius: float, val: int = 0) -> None:
        """Rasterizes a circular pillar/column into the given grid."""
        gcx, gcy = self.world_to_grid(cx, cy)
        gradius = int(math.ceil(radius / self.resolution))
        for gy in range(max(0, gcy - gradius), min(self.grid_height, gcy + gradius + 1)):
            for gx in range(max(0, gcx - gradius), min(self.grid_width, gcx + gradius + 1)):
                wx, wy = self.grid_to_world(gx, gy)
                if (wx - cx) ** 2 + (wy - cy) ** 2 <= radius ** 2:
                    grid[gy, gx] = val

    def _build_maps(self) -> None:
        """Constructs outer walls, support columns, and shelf partitions."""
        # 1. Outer perimeter walls (thickness 1.0m)
        wall_thick = 1.0
        for grid in (self.ground_grid, self.aerial_grid):
            self._draw_box(grid, 0.0, self.width, 0.0, wall_thick)
            self._draw_box(grid, 0.0, self.width, self.height - wall_thick, self.height)
            self._draw_box(grid, 0.0, wall_thick, 0.0, self.height)
            self._draw_box(grid, self.width - wall_thick, self.width, 0.0, self.height)

        # 2. Structural columns (present in both ground and aerial)
        for cx, cy, cr in self.columns:
            self._draw_circle(self.ground_grid, cx, cy, cr)
            self._draw_circle(self.aerial_grid, cx, cy, cr)

        # 3. Ground-only obstacles: Narrow aisle shelf dividers
        # Divider 1: between Aisle D and C
        self._draw_box(self.ground_grid, 6.0, 54.0, 16.0, 17.0)
        # Divider 2: between Aisle C and B
        self._draw_box(self.ground_grid, 6.0, 54.0, 20.5, 21.5)
        # Divider 3: between Aisle B and A
        self._draw_box(self.ground_grid, 6.0, 54.0, 25.0, 26.0)
        # Divider 4: between Aisle A and Staging with doorway gaps
        self._draw_box(self.ground_grid, 6.0, 18.0, 29.8, 31.0)
        self._draw_box(self.ground_grid, 24.0, 36.0, 29.8, 31.0)
        self._draw_box(self.ground_grid, 42.0, 54.0, 29.8, 31.0)

    def is_in_narrow_aisle(self, x: float, y: float) -> bool:
        """
        Tests whether the point lies within any designated narrow aisle (A-D).

        Args:
            x: World x-coordinate in meters.
            y: World y-coordinate in meters.

        Returns:
            bool: True if inside Aisles A, B, C, or D.
        """
        for z in self.zones:
            if z.is_narrow_aisle and z.contains(x, y):
                return True
        return False

    def is_state_valid(
        self,
        x: float,
        y: float,
        bounding_radius: float = 0.5,
        is_aerial: bool = False,
        narrow_aisle_capable: bool = False
    ) -> bool:
        """
        Continuous collision and zone restriction validator.

        Checks:
        1. Outer wall boundary limits.
        2. Narrow-aisle capability constraint (Forklifts cannot enter Aisles A-D).
        3. Occupancy grid clearance over robot bounding radius circle.

        Args:
            x: World x-coordinate in meters.
            y: World y-coordinate in meters.
            bounding_radius: Robot footprint radius in meters.
            is_aerial: If True, uses aerial_grid instead of ground_grid.
            narrow_aisle_capable: If False for ground robot, rejects points in narrow aisles.

        Returns:
            bool: True if point is collision-free and complies with zone rules.
        """
        # 1. Check outer boundary
        if (
            x - bounding_radius < 1.0 or x + bounding_radius > self.width - 1.0 or
            y - bounding_radius < 1.0 or y + bounding_radius > self.height - 1.0
        ):
            return False

        # 2. Check narrow aisle restrictions for ground vehicles
        if not is_aerial and not narrow_aisle_capable:
            if self.is_in_narrow_aisle(x, y):
                return False

        # 3. Collision check on occupancy grid
        grid = self.aerial_grid if is_aerial else self.ground_grid
        gx, gy = self.world_to_grid(x, y)
        gradius = int(math.ceil(bounding_radius / self.resolution))

        for dy in range(-gradius, gradius + 1):
            for dx in range(-gradius, gradius + 1):
                cur_gx = gx + dx
                cur_gy = gy + dy
                if 0 <= cur_gx < self.grid_width and 0 <= cur_gy < self.grid_height:
                    wx, wy = self.grid_to_world(cur_gx, cur_gy)
                    if (wx - x) ** 2 + (wy - y) ** 2 <= bounding_radius ** 2:
                        if grid[cur_gy, cur_gx] < 128:  # Occupied cell
                            return False
        return True

    def save_pgm_maps(self, output_dir: str) -> None:
        """
        Exports ground and aerial occupancy grids to ROS-standard PGM + YAML map files.

        Args:
            output_dir: Target directory path where maps will be written.
        """
        os.makedirs(output_dir, exist_ok=True)

        ground_path = os.path.join(output_dir, "warehouse_map.pgm")
        ground_img = Image.fromarray(self.ground_grid)
        ground_img.save(ground_path)

        aerial_path = os.path.join(output_dir, "warehouse_map_aerial.pgm")
        aerial_img = Image.fromarray(self.aerial_grid)
        aerial_img.save(aerial_path)

        for pgm_name, yaml_name in [
            ("warehouse_map.pgm", "warehouse_map.yaml"),
            ("warehouse_map_aerial.pgm", "warehouse_map_aerial.yaml")
        ]:
            yaml_path = os.path.join(output_dir, yaml_name)
            with open(yaml_path, "w") as f:
                f.write(f"image: {pgm_name}\n")
                f.write(f"resolution: {self.resolution:.5f}\n")
                f.write(f"origin: [ 0.000000, 0.000000, 0.000000 ]\n")
                f.write(f"negate: 0\n")
                f.write(f"occupied_thresh: 0.80\n")
                f.write(f"free_thresh: 0.196\n")
