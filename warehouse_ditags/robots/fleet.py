"""
Fleet Management & Q-Matrix Generation Module for D-ITAGS.

Maintains the heterogeneous robot fleet, tracks operational instances,
and computes the species trait matrix Q used in Allocation Percentage Remaining (APR)
calculations according to Equation (1).
"""

from typing import List, Dict, Optional
import numpy as np
from warehouse_ditags.robots.species import Species, create_default_species, TRAIT_COUNT
from warehouse_ditags.robots.robot import Robot, RobotState


class Fleet:
    """
    Fleet manager holding species definitions and active robot instances.

    Attributes:
        species (Dict[str, Species]): Map of species name to Species configuration.
        robots (Dict[str, Robot]): Map of robot ID to active Robot instance.
    """

    def __init__(self, species_dict: Optional[Dict[str, Species]] = None):
        """
        Initializes Fleet with species configuration or default species.

        Args:
            species_dict: Optional custom species map. Defaults to create_default_species().
        """
        self.species: Dict[str, Species] = species_dict or create_default_species()
        self.robots: Dict[str, Robot] = {}
        self._next_id_counter: Dict[str, int] = {k: 0 for k in self.species}

    def add_robot(
        self,
        species_name: str,
        x: float,
        y: float,
        yaw: float = 0.0,
        robot_id: Optional[str] = None
    ) -> Robot:
        """
        Spawns a new robot into the fleet.

        Args:
            species_name: Valid species key ('drone', 'forklift', 'iwhub').
            x: Initial world x-coordinate in meters.
            y: Initial world y-coordinate in meters.
            yaw: Initial heading angle in radians.
            robot_id: Optional custom identifier. If None, auto-generated (e.g. 'drone_0').

        Returns:
            Robot: The newly created and registered Robot instance.

        Raises:
            ValueError: If species_name is not in registered species.
        """
        if species_name not in self.species:
            raise ValueError(f"Unknown species '{species_name}'. Registered: {list(self.species.keys())}")
        spec = self.species[species_name]
        if robot_id is None:
            count = self._next_id_counter[species_name]
            robot_id = f"{species_name}_{count}"
            self._next_id_counter[species_name] += 1
        else:
            self._next_id_counter[species_name] += 1

        robot = Robot(
            id=robot_id,
            species_name=species_name,
            species=spec,
            x=x,
            y=y,
            yaw=yaw
        )
        self.robots[robot_id] = robot
        return robot

    def remove_robot(self, robot_id: str) -> Optional[Robot]:
        """
        Removes a robot from the fleet (e.g. decommissioned or retired).

        Args:
            robot_id: Identifier of the robot to remove.

        Returns:
            Optional[Robot]: The removed robot instance, or None if not found.
        """
        return self.robots.pop(robot_id, None)

    def get_robots_by_species(self, species_name: str) -> List[Robot]:
        """
        Queries all robots belonging to a given species.

        Args:
            species_name: Species name ('drone', 'forklift', or 'iwhub').

        Returns:
            List[Robot]: Filtered list of robots.
        """
        return [r for r in self.robots.values() if r.species_name == species_name]

    def get_species_trait_matrix(self) -> np.ndarray:
        """
        Builds the canonical Q capability matrix of shape (|Species|, |Traits|).
        Row order corresponds to sorted species names.

        Returns:
            np.ndarray: 2D array of shape (S, 8) with dtype float64.
        """
        sorted_species_names = sorted(self.species.keys())
        matrix = []
        for name in sorted_species_names:
            matrix.append(self.species[name].get_trait_vector())
        return np.array(matrix, dtype=np.float64)

    def get_species_index_map(self) -> Dict[str, int]:
        """
        Returns mapping from sorted species name to row index in Q matrix.

        Returns:
            Dict[str, int]: Species name to row index dictionary.
        """
        sorted_species_names = sorted(self.species.keys())
        return {name: idx for idx, name in enumerate(sorted_species_names)}


def create_default_fleet(
    drone_count: int = 2,
    forklift_count: int = 3,
    iwhub_count: int = 4
) -> Fleet:
    """
    Constructs a balanced default heterogeneous fleet for the 60m x 50m warehouse.

    Args:
        drone_count: Number of aerial surveillance quadcopters (default 2).
        forklift_count: Number of ground heavy lift forklifts (default 3).
        iwhub_count: Number of narrow-aisle capable AMRs (default 4).

    Returns:
        Fleet: Fully populated fleet with robots placed at their respective home zones.
    """
    fleet = Fleet()
    # Drones start at charging pad zone (x=[42, 54], y=5.0)
    for i in range(drone_count):
        fleet.add_robot("drone", x=42.0 + i * 4.0, y=5.0, yaw=0.0)

    # Forklifts start at receiving/staging boundary (x=[18, 30], y=36.0)
    for i in range(forklift_count):
        fleet.add_robot("forklift", x=18.0 + i * 4.0, y=36.0, yaw=0.0)

    # iw.hubs start at delivery/narrow aisle crossway (x=[8, 28], y=10.0)
    for i in range(iwhub_count):
        fleet.add_robot("iwhub", x=8.0 + i * 5.0, y=10.0, yaw=0.0)

    return fleet
