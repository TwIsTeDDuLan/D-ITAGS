"""
Robot Species & Trait Vector Definition Module for D-ITAGS.

Defines the 8-dimensional trait vector space according to D-ITAGS Section III & IV.
Maps heterogeneous robot capabilities (Drones, Forklifts, and iw.hub AMRs)
into the fleet capability matrix Q used in Allocation Percentage Remaining (APR) Equation (1).
"""

from dataclasses import dataclass
from typing import List, Dict
import numpy as np


TRAIT_NAMES: List[str] = [
    "is_aerial",              # Index 0: Binary flag (1 if aerial quadcopter, 0 if ground vehicle)
    "max_velocity",           # Index 1: Top cruising velocity in m/s
    "camera_fidelity",        # Index 2: Vision sensor resolution in Megapixels (MP)
    "battery_capacity",       # Index 3: Maximum battery percentage rating (100.0)
    "lidar_2d_range",         # Index 4: Horizontal safety planar lidar range in meters
    "lift_capacity",          # Index 5: Maximum vertical payload capacity in kilograms (kg)
    "narrow_aisle_capable",   # Index 6: Binary flag (1 if width < 0.8m allowing aisle access)
    "drone_nav_signal"        # Index 7: Binary flag (1 if broadcasting navigation beacons)
]

TRAIT_COUNT: int = len(TRAIT_NAMES)


@dataclass
class Species:
    """
    Physical and functional trait definition for a robot archetype.

    Attributes:
        name (str): Identifier of the species ('drone', 'forklift', 'iwhub').
        traits (List[float]): 8-element list matching TRAIT_NAMES layout.
        bounding_radius (float): Collision footprint radius in meters for continuous SE(2) planning.
        speed (float): Nominal kinematic linear translation velocity in m/s.
        mp_index (int): Motion planner index (0 for ground roadmap, 1 for aerial roadmap).
    """
    name: str
    traits: List[float]
    bounding_radius: float
    speed: float
    mp_index: int

    def get_trait_vector(self) -> np.ndarray:
        """
        Returns the 8-element capability vector as a NumPy array.

        Returns:
            np.ndarray: 1D array of shape (8,) with dtype float64.
        """
        return np.array(self.traits, dtype=np.float64)


def create_default_species() -> Dict[str, Species]:
    """
    Instantiates standard warehouse species trait configurations.

    Archetypes:
    - Drone: Aerial, 3.0 m/s, 20 MP HD camera, 100% battery, 0 kg lift, broadcasts nav beacon.
    - Forklift: Ground, 1.5 m/s, 8m lidar, 500 kg lift, wide open areas & staging only.
    - iw.hub AMR: Ground, 2.2 m/s, 8m lidar, 1,000 kg heavy lift, narrow aisle access capable.

    Returns:
        Dict[str, Species]: Dictionary mapping species names to Species instances.
    """
    return {
        "drone": Species(
            name="drone",
            traits=[1.0, 3.0, 20.0, 100.0, 0.0, 0.0, 0.0, 1.0],
            bounding_radius=0.4,
            speed=3.0,
            mp_index=1
        ),
        "forklift": Species(
            name="forklift",
            traits=[0.0, 1.5, 0.0, 0.0, 8.0, 500.0, 0.0, 0.0],
            bounding_radius=0.9,
            speed=1.5,
            mp_index=0
        ),
        "iwhub": Species(
            name="iwhub",
            traits=[0.0, 2.2, 0.0, 0.0, 8.0, 1000.0, 1.0, 0.0],
            bounding_radius=0.6,
            speed=2.2,
            mp_index=0
        )
    }
