"""
Drone Battery & Power Management Module for D-ITAGS.

Tracks battery depletion, idle discharge, and wireless charging pad replenishment
for aerial surveillance quadcopters in the warehouse environment.
Fires Return-to-Base (RTB) flags that trigger targeted repair AGENT_FAILURE events.
"""

from dataclasses import dataclass


@dataclass
class DroneBatteryState:
    """
    Manages continuous battery percentage and power lifecycle for aerial drones.

    Attributes:
        battery_percentage (float): Current state of charge in range [0.0, 100.0].
        discharge_rate_per_sec (float): Depletion rate during active flight (%/s).
            Default 0.05%/s (~3% per minute, ~33 min continuous flight).
        charge_rate_per_sec (float): Recharge rate on wireless pad (%/s).
            Default 0.5%/s (~30% per minute, full charge in ~3.3 min).
        rtb_threshold (float): Battery percentage triggering Return-to-Base (20.0%).
        critical_threshold (float): Emergency low battery cutoff (10.0%).
    """
    battery_percentage: float = 100.0
    discharge_rate_per_sec: float = 0.05
    charge_rate_per_sec: float = 0.5
    rtb_threshold: float = 20.0
    critical_threshold: float = 10.0

    def update(self, dt: float, is_flying: bool, is_charging: bool) -> None:
        """
        Integrates battery state forward by dt seconds.

        Args:
            dt: Time step duration in seconds.
            is_flying: True if drone is currently navigating or guiding AMRs.
            is_charging: True if drone is physically docked at a charging pad.
        """
        if is_charging:
            self.battery_percentage = min(100.0, self.battery_percentage + self.charge_rate_per_sec * dt)
        elif is_flying:
            self.battery_percentage = max(0.0, self.battery_percentage - self.discharge_rate_per_sec * dt)
        else:
            # Standby/idle quiescent drain (10% of active flight drain)
            self.battery_percentage = max(0.0, self.battery_percentage - (self.discharge_rate_per_sec * 0.1) * dt)

    def needs_charge(self) -> bool:
        """
        Checks if the drone battery has fallen to or below the RTB threshold.

        Returns:
            bool: True if battery <= rtb_threshold (20%), requiring immediate docking.
        """
        return self.battery_percentage <= self.rtb_threshold

    def is_critical(self) -> bool:
        """
        Checks if the drone battery has reached emergency critical level.

        Returns:
            bool: True if battery <= critical_threshold (10%).
        """
        return self.battery_percentage <= self.critical_threshold

    def is_fully_charged(self) -> bool:
        """
        Checks if the drone has completed replenishment on the charging pad.

        Returns:
            bool: True if battery >= 98.0%, ready to be redeployed.
        """
        return self.battery_percentage >= 98.0
