"""
Binary Task Eligibility & Manipulation Capability Constraint Module.

Enforces explicit physical eligibility constraints:
    x_{ij} = 0 when robot i is physically incapable of executing task j.

Distinguishes raw payload carrying capacity from vertical manipulation / stacking capability:
- Heavy transport: Both Forklifts and iw.hub AMRs are capable (payload >= 100 kg).
- Vertical pallet stacking: Forklifts ONLY (hydraulic vertical mast/forks). iw.hubs have NO vertical lift mechanism.
- Narrow aisle navigation & sorting: iw.hub AMRs ONLY (compact chassis width < 0.8m). Forklifts are too wide (> 0.8m).
- Health & availability: Disabled or low-battery robots are strictly ineligible (x_{ij} = 0).
"""

from typing import Dict, Any, Optional
from warehouse_ditags.scheduling.schedule import Task
from warehouse_ditags.robots.robot import Robot, RobotState


def is_robot_eligible_for_task(robot: Robot, task: Task) -> bool:
    """
    Evaluates whether robot i satisfies the hard binary capability constraint for task j.

    Returns False if x_{ij} must be 0, regardless of how attractive the robot's
    other numerical traits might be.

    Args:
        robot (Robot): Candidate robot instance.
        task (Task): Warehouse mission to be executed.

    Returns:
        bool: True if physically capable (x_{ij} in {0, 1}), False if strictly forbidden (x_{ij} = 0).
    """
    # 1. Robot health and operational status check
    # Disabled, failed, or depleted battery robots are physically incapable of undertaking tasks
    if robot.state in (RobotState.LOW_BATTERY, RobotState.CHARGING, RobotState.FAILED):
        return False

    species = robot.species
    raw_capabilities = getattr(species, "capabilities", None) or {}
    traits = species.traits

    # Infer physical capabilities from species traits if explicit capability dict was omitted
    if raw_capabilities:
        capabilities = raw_capabilities
    else:
        is_aerial = len(traits) >= 1 and traits[0] > 0.5
        narrow_ok = len(traits) >= 7 and traits[6] > 0.5
        heavy_ok = (not is_aerial) and len(traits) >= 5 and traits[4] > 0.5
        # Only non-narrow-aisle ground forklifts possess hydraulic vertical stacking masts
        stack_ok = (not is_aerial) and (not narrow_ok) and len(traits) >= 6 and traits[5] > 0.5
        capabilities = {
            "heavy_transport": heavy_ok,
            "narrow_aisle_navigation": is_aerial or narrow_ok,
            "vertical_pallet_stacking": stack_ok,
            "sorting": (not is_aerial) and narrow_ok,
        }

    task_type = getattr(task, "task_type", "").lower()
    desired = task.desired_traits

    # Determine task classification if not explicitly annotated in task_type
    if not task_type:
        if len(desired) >= 8:
            if desired[5] > 0.5:
                task_type = "stacking"
            elif desired[6] > 0.5:
                task_type = "sorting"
            elif desired[4] > 0.5 or (desired[1] > 0.0 and desired[0] < 0.5):
                task_type = "transport"

    # 2. Aerial Drone Eligibility & Supervision Checks
    # Quadcopters operate in the aerial navigation layer (Z > 3m).
    # Drones CANNOT carry heavy 100/150kg pallets (0kg lift), stack pallets vertically,
    # or perform narrow-aisle ground bin sorting.
    # Drones CAN ONLY participate in tasks that explicitly require aerial supervisory capabilities:
    # - Overhead camera inspection (camera_fidelity >= 20 MP) during vertical stacking
    # - Aerial guidance beacon escort (drone_nav_signal == 1) during heavy transport / blind crossings
    # - Aerial zone coverage / patrol (is_aerial == 1)
    has_aerial_req = len(desired) >= 8 and (desired[0] > 0.5 or desired[2] > 0.5 or desired[7] > 0.5)
    if robot.is_aerial:
        if not has_aerial_req:
            # Task has no aerial supervisory requirement -> Drones are physically ineligible (x_{ij} = 0)
            return False
        # Drone satisfies the aerial supervision requirement in the coalition
        return True

    # 3. Vertical Pallet Stacking (Staging Area)
    # Stacking requires a vertical lift mast/forks to place pallets up to 5-high.
    # Forklift = Yes, iw.hub = No, Drone = Overhead camera only (handled above).
    requires_stacking = task_type == "stacking" or (len(desired) >= 6 and desired[5] > 0.5)
    if requires_stacking:
        if not capabilities.get("vertical_pallet_stacking", False):
            # iw.hubs lack vertical lift manipulation mechanisms -> x_{ij} = 0
            return False
        return True

    # 4. Narrow Aisle Navigation & Sorting (Aisles A-D)
    # Narrow aisles (y in [12.5, 29.5]) have width < 0.8m.
    # iw.hub = Yes (chassis 0.6m), Forklift = No (chassis 1.8m > 0.8m aisle width).
    requires_narrow_aisle = task_type == "sorting" or (len(desired) >= 7 and desired[6] > 0.5)
    if requires_narrow_aisle:
        if not capabilities.get("narrow_aisle_navigation", False) or not capabilities.get("sorting", False):
            # Forklifts cannot enter narrow aisles -> x_{ij} = 0
            return False
        return True

    # 5. Heavy Transport (Receiving Dock -> Staging Area)
    # Pallets are standard 100kg or heavy 150kg.
    # Forklift = Yes, iw.hub = Yes.
    requires_transport = task_type == "transport" or (len(desired) >= 5 and desired[4] > 0.5)
    if requires_transport:
        if not capabilities.get("heavy_transport", False):
            return False
        return True

    # Default ground task check: eligible if ground robot
    return True

