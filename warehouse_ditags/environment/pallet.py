"""
Pallet Entity & Staging Slot Stacking Module for D-ITAGS.

Models physical warehouse cargo:
- Color-coded payloads (Red, Green, Blue)
- Nominal (100 kg) and heavy (150 kg) weights
- Vertical stacking constraints in Staging Area slots (max 5 high, max 500 kg capacity)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple, Optional


class PalletColor(Enum):
    """Color classification for warehouse pallets."""
    RED = "red"
    GREEN = "green"
    BLUE = "blue"

    @property
    def rgb(self) -> Tuple[int, int, int]:
        """RGB color tuple for Pygame rendering."""
        if self == PalletColor.RED:
            return (220, 53, 69)
        elif self == PalletColor.GREEN:
            return (40, 167, 69)
        elif self == PalletColor.BLUE:
            return (0, 123, 255)
        return (100, 100, 100)


class PalletState(Enum):
    """Lifecycle states of a pallet in the warehouse workflow."""
    ARRIVED = "arrived"                                # Inbound at receiving dock
    IN_TRANSIT_TO_STAGING = "in_transit_to_staging"    # Lifted by forklift heading to staging
    STAGED = "staged"                                  # Positioned in a vertical staging slot
    IN_TRANSIT_TO_AISLE = "in_transit_to_aisle"        # Lifted by iw.hub moving toward racks
    STORED = "stored"                                  # Stored in designated rack aisle
    DELIVERED = "delivered"                            # Successfully dispatched


@dataclass
class Pallet:
    """
    Physical cargo pallet unit.

    Attributes:
        id (str): Unique pallet identifier (e.g. 'pallet_1').
        weight (float): Mass in kilograms (100.0 kg standard, 150.0 kg heavy).
        color (PalletColor): Color classification.
        current_x (float): Continuous world x-coordinate in meters.
        current_y (float): Continuous world y-coordinate in meters.
        current_yaw (float): Continuous heading angle in radians.
        target_slot_id (Optional[str]): Assigned destination staging slot ID.
        state (PalletState): Current lifecycle state.
        lifted_by_robot_id (Optional[str]): ID of robot currently carrying this pallet.
        stack_position (int): Vertical position index (0 = ground base, up to 4).
    """
    id: str
    weight: float = 100.0
    color: PalletColor = PalletColor.BLUE
    current_x: float = 0.0
    current_y: float = 0.0
    current_yaw: float = 0.0
    target_slot_id: Optional[str] = None
    state: PalletState = PalletState.ARRIVED
    lifted_by_robot_id: Optional[str] = None
    stack_position: int = 0

    def is_heavy(self) -> bool:
        """Returns True if pallet exceeds standard 100 kg weight."""
        return self.weight > 100.0


@dataclass
class StagingSlot:
    """
    Designated vertical stacking footprint in the Staging Area.

    Attributes:
        slot_id (str): Unique slot designation ('slot_0', 'slot_1', etc.).
        x (float): Center world x-coordinate in meters.
        y (float): Center world y-coordinate in meters.
        max_stack (int): Maximum vertical capacity (default 5 pallets).
        max_weight_capacity (float): Structural payload ceiling in kg (default 500.0 kg).
        pallets (List[Pallet]): Stack of currently stored pallets (bottom to top).
    """
    slot_id: str
    x: float
    y: float
    max_stack: int = 5
    max_weight_capacity: float = 500.0
    pallets: List[Pallet] = field(default_factory=list)

    @property
    def current_weight(self) -> float:
        """Returns aggregate mass of all pallets currently in this slot."""
        return sum(p.weight for p in self.pallets)

    @property
    def count(self) -> int:
        """Returns current count of pallets stacked in this slot."""
        return len(self.pallets)

    def can_accept(self, pallet: Pallet) -> bool:
        """
        Validates stacking height and structural weight capacity limits.

        Args:
            pallet: The incoming Pallet to test.

        Returns:
            bool: True if slot has room (< 5) and will not exceed 500 kg.
        """
        return (
            len(self.pallets) < self.max_stack and
            (self.current_weight + pallet.weight) <= self.max_weight_capacity
        )

    def add_pallet(self, pallet: Pallet) -> bool:
        """
        Pushes a pallet onto the top of the stack if accepted.

        Args:
            pallet: Pallet to stack.

        Returns:
            bool: True if successfully added, False if capacity exceeded.
        """
        if self.can_accept(pallet):
            pallet.stack_position = len(self.pallets)
            pallet.current_x = self.x
            pallet.current_y = self.y
            self.pallets.append(pallet)
            return True
        return False

    def remove_top_pallet(self) -> Optional[Pallet]:
        """
        Pops the top pallet off the vertical stack.

        Returns:
            Optional[Pallet]: The top Pallet, or None if the slot is empty.
        """
        if self.pallets:
            return self.pallets.pop()
        return None
