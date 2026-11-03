"""
Warehouse Spatial Zones & Operational Boundaries Module for D-ITAGS.

Defines 2D functional regions (Receiving, Staging, Narrow Aisles A-D, Delivery,
and Charging Pads) and enforces species accessibility constraints (e.g. Forklift exclusion
from narrow aisles).
"""

from dataclasses import dataclass
from enum import Enum
import random
from typing import List, Tuple, Optional


class ZoneType(Enum):
    """Enumeration of semantic warehouse zone classifications."""
    RECEIVING = "receiving"            # Inbound dock where pallets first arrive
    STAGING = "staging"                # Buffer zone containing pallet stacking slots
    NARROW_AISLE_A = "narrow_aisle_a"  # High-density rack aisle A (y in [26.0, 29.5])
    NARROW_AISLE_B = "narrow_aisle_b"  # High-density rack aisle B (y in [21.5, 25.0])
    NARROW_AISLE_C = "narrow_aisle_c"  # High-density rack aisle C (y in [17.0, 20.5])
    NARROW_AISLE_D = "narrow_aisle_d"  # High-density rack aisle D (y in [12.5, 16.0])
    DELIVERY = "delivery"              # Outbound dispatch terminal
    CHARGING_PAD = "charging_pad"      # Drone automated wireless charging landing pads


@dataclass
class Zone:
    """
    Rectangular operational region within continuous SE(2) warehouse space.

    Attributes:
        name (str): Human-readable zone designation.
        zone_type (ZoneType): Semantic category.
        x_min (float): Left boundary in meters.
        x_max (float): Right boundary in meters.
        y_min (float): Lower boundary in meters.
        y_max (float): Upper boundary in meters.
        allowed_species (List[str]): List of species names permitted to operate within this zone.
        is_narrow_aisle (bool): If True, restricts entrance strictly to narrow-aisle capable robots.
        color_rgb (Tuple[int, int, int]): Display color tuple for Pygame rendering.
    """
    name: str
    zone_type: ZoneType
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    allowed_species: List[str]
    is_narrow_aisle: bool = False
    color_rgb: Tuple[int, int, int] = (200, 200, 200)

    def contains(self, x: float, y: float) -> bool:
        """
        Tests whether an (x, y) coordinate falls inside this zone's bounding box.

        Args:
            x: World x-coordinate in meters.
            y: World y-coordinate in meters.

        Returns:
            bool: True if (x, y) is within bounds.
        """
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def sample_point(self, margin: float = 0.5) -> Tuple[float, float]:
        """
        Uniformly samples an interior point offset from the zone boundaries.

        Args:
            margin: Buffer distance inside boundaries in meters.

        Returns:
            Tuple[float, float]: Random (x, y) coordinates.
        """
        x = random.uniform(self.x_min + margin, self.x_max - margin)
        y = random.uniform(self.y_min + margin, self.y_max - margin)
        return x, y

    @property
    def center(self) -> Tuple[float, float]:
        """Returns the geometric center (cx, cy) of the zone in meters."""
        return (self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0


def create_standard_warehouse_zones() -> List[Zone]:
    """
    Constructs the standard warehouse zoning plan (60m x 50m environment).

    Layout:
    - Receiving Dock: [2, 20] x [32, 48] (Receives incoming pallets)
    - Staging Area: [22, 58] x [32, 48] (Houses pallet stacking slots)
    - Narrow Aisles A-D: [2, 58] x [12.5, 29.5] (Separated by shelf dividers; iw.hub and Drone only)
    - Delivery Area: [2, 36] x [2, 10.5] (Dispatch shipping docks)
    - Charging Pad Area: [38, 58] x [2, 10.5] (Wireless charging pads)

    Returns:
        List[Zone]: List of configured Zone instances.
    """
    zones = [
        Zone(
            name="Receiving",
            zone_type=ZoneType.RECEIVING,
            x_min=2.0, x_max=20.0,
            y_min=32.0, y_max=48.0,
            allowed_species=["drone", "forklift", "iwhub"],
            is_narrow_aisle=False,
            color_rgb=(220, 235, 252)  # Soft blue
        ),
        Zone(
            name="Staging",
            zone_type=ZoneType.STAGING,
            x_min=22.0, x_max=58.0,
            y_min=32.0, y_max=48.0,
            allowed_species=["drone", "forklift", "iwhub"],
            is_narrow_aisle=False,
            color_rgb=(255, 243, 205)  # Soft amber
        ),
        Zone(
            name="Narrow_Aisle_A",
            zone_type=ZoneType.NARROW_AISLE_A,
            x_min=2.0, x_max=58.0,
            y_min=26.0, y_max=29.5,
            allowed_species=["drone", "iwhub"],
            is_narrow_aisle=True,
            color_rgb=(230, 245, 230)  # Soft green
        ),
        Zone(
            name="Narrow_Aisle_B",
            zone_type=ZoneType.NARROW_AISLE_B,
            x_min=2.0, x_max=58.0,
            y_min=21.5, y_max=25.0,
            allowed_species=["drone", "iwhub"],
            is_narrow_aisle=True,
            color_rgb=(230, 245, 230)
        ),
        Zone(
            name="Narrow_Aisle_C",
            zone_type=ZoneType.NARROW_AISLE_C,
            x_min=2.0, x_max=58.0,
            y_min=17.0, y_max=20.5,
            allowed_species=["drone", "iwhub"],
            is_narrow_aisle=True,
            color_rgb=(230, 245, 230)
        ),
        Zone(
            name="Narrow_Aisle_D",
            zone_type=ZoneType.NARROW_AISLE_D,
            x_min=2.0, x_max=58.0,
            y_min=12.5, y_max=16.0,
            allowed_species=["drone", "iwhub"],
            is_narrow_aisle=True,
            color_rgb=(230, 245, 230)
        ),
        Zone(
            name="Delivery",
            zone_type=ZoneType.DELIVERY,
            x_min=2.0, x_max=36.0,
            y_min=2.0, y_max=10.5,
            allowed_species=["drone", "forklift", "iwhub"],
            is_narrow_aisle=False,
            color_rgb=(245, 225, 245)  # Soft purple
        ),
        Zone(
            name="Charging_Pad",
            zone_type=ZoneType.CHARGING_PAD,
            x_min=38.0, x_max=58.0,
            y_min=2.0, y_max=10.5,
            allowed_species=["drone", "forklift", "iwhub"],
            is_narrow_aisle=False,
            color_rgb=(230, 230, 230)  # Soft gray
        ),
    ]
    return zones
