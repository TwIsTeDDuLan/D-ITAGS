"""
Dynamic Pallet Arrival Stream Module for D-ITAGS.

Simulates non-stationary inbound cargo logistics:
Pallets arrive randomly at the Receiving Dock with randomized color classification
(Red, Green, Blue) and stochastic weight variations (standard 100 kg or heavy 150 kg).
"""

import random
from typing import List, Optional
from warehouse_ditags.environment.pallet import Pallet, PalletColor, PalletState
from warehouse_ditags.scheduling.schedule import Task


class PalletArrivalStream:
    """
    Stochastic generator for incoming pallet arrivals at the warehouse receiving bay.

    Attributes:
        min_interval (float): Minimum seconds between consecutive arrivals.
        max_interval (float): Maximum seconds between consecutive arrivals.
        heavy_pallet_prob (float): Probability that an incoming pallet is 150kg (default 0.15).
        time_until_next_arrival (float): Countdown timer in seconds to next arrival.
        pallet_counter (int): Total count of spawned pallets.
    """

    def __init__(
        self,
        min_interval_sec: float = 25.0,
        max_interval_sec: float = 50.0,
        heavy_pallet_prob: float = 0.15
    ):
        """
        Initializes the pallet arrival process.

        Args:
            min_interval_sec: Minimum arrival interval in seconds (default 25.0).
            max_interval_sec: Maximum arrival interval in seconds (default 50.0).
            heavy_pallet_prob: Probability of spawning a 150 kg heavy pallet (default 0.15).
        """
        self.min_interval = min_interval_sec
        self.max_interval = max_interval_sec
        self.heavy_pallet_prob = heavy_pallet_prob
        self.time_until_next_arrival = random.uniform(5.0, 15.0)
        self.pallet_counter = 0

    def step(self, dt: float) -> Optional[Pallet]:
        """
        Advances the Poisson arrival countdown by dt seconds.

        Args:
            dt: Elapsed simulation time step in seconds.

        Returns:
            Optional[Pallet]: Newly spawned Pallet instance if an arrival occurred, else None.
        """
        self.time_until_next_arrival -= dt
        if self.time_until_next_arrival <= 0.0:
            self.time_until_next_arrival = random.uniform(self.min_interval, self.max_interval)
            self.pallet_counter += 1

            color = random.choice([PalletColor.RED, PalletColor.GREEN, PalletColor.BLUE])
            is_heavy = (random.random() < self.heavy_pallet_prob)
            weight = 150.0 if is_heavy else 100.0

            # Arrives at Receiving dock (x in [5, 15], y in [43, 46])
            x = random.uniform(5.0, 15.0)
            y = random.uniform(43.0, 46.0)

            pallet = Pallet(
                id=f"pallet_{self.pallet_counter}",
                weight=weight,
                color=color,
                current_x=x,
                current_y=y,
                current_yaw=0.0,
                state=PalletState.ARRIVED
            )
            return pallet
        return None
