"""
Disruption Event Generator Module for D-ITAGS.

Monitors real-time warehouse execution state and fires `RepairEvent` triggers:
- Deterministic events: Drone battery dropping below Return-to-Base threshold (<= 20%)
  (de-duplicated per discharge cycle so each RTB event triggers cleanly once).
- Stochastic events: Environmental traffic congestion delays or unexpected aerial-escort upgrades.
"""

import random
from typing import List, Set
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.robots.robot import RobotState
from warehouse_ditags.scheduling.schedule import Task


class EventGenerator:
    """
    Monitors simulation conditions and generates targeted repair events.

    Attributes:
        fleet (Fleet): Fleet instance being monitored.
        enable_stochastic_events (bool): If True, occasionally introduces random delays/escort upgrades.
        event_interval_sec (float): Average interval between random disruptions.
        time_until_next_event (float): Countdown timer in seconds.
        reported_low_battery (Set[str]): Tracks drones currently in an active RTB/charging cycle.
    """

    def __init__(
        self,
        fleet: Fleet,
        enable_stochastic_events: bool = True,
        event_interval_sec: float = 45.0
    ):
        self.fleet = fleet
        self.enable_stochastic_events = enable_stochastic_events
        self.event_interval_sec = event_interval_sec
        self.time_until_next_event = event_interval_sec
        self.reported_low_battery: Set[str] = set()

    def clear_drone_flag(self, robot_id: str) -> None:
        """Clears low-battery event lock once a drone finishes charging."""
        self.reported_low_battery.discard(robot_id)

    def check_events(
        self,
        sim_time: float,
        dt: float,
        tasks: List[Task]
    ) -> List[RepairEvent]:
        """
        Evaluates battery levels and timers to generate pending RepairEvents.
        """
        events: List[RepairEvent] = []

        # 1. Deterministic event: Check Drone Low Battery (<= 20%) once per discharge cycle
        for r_id, r in self.fleet.robots.items():
            if r.is_aerial and r.drone_battery is not None:
                if r.drone_battery.is_fully_charged() and r_id in self.reported_low_battery:
                    self.reported_low_battery.discard(r_id)
                elif (
                    r.drone_battery.needs_charge()
                    and r.state not in (RobotState.CHARGING, RobotState.FAILED)
                    and r_id not in self.reported_low_battery
                ):
                    self.reported_low_battery.add(r_id)
                    events.append(RepairEvent(
                        event_type=EventType.AGENT_FAILURE,
                        timestamp=sim_time,
                        robot_id=r_id,
                        details={
                            "reason": "low_battery_rtb",
                            "battery": round(r.drone_battery.battery_percentage, 1)
                        }
                    ))

        # 2. Stochastic events for realistic disturbance modeling
        if self.enable_stochastic_events and tasks:
            self.time_until_next_event -= dt
            if self.time_until_next_event <= 0.0:
                self.time_until_next_event = random.uniform(35.0, 65.0)

                active_tasks = [t for t in tasks if not t.is_completed]
                if active_tasks:
                    target_task = random.choice(active_tasks)
                    operational_drones = [
                        d for d in self.fleet.get_robots_by_species("drone")
                        if d.is_operational
                    ]
                    event_choice = random.choice([
                        EventType.TASK_DELAY,
                        EventType.INCREASED_TRAITS
                    ])

                    if event_choice == EventType.TASK_DELAY or not operational_drones:
                        events.append(RepairEvent(
                            event_type=EventType.TASK_DELAY,
                            timestamp=sim_time,
                            task_id=target_task.id,
                            details={"delay_seconds": 6.0, "cause": "aisle_congestion"}
                        ))
                    elif event_choice == EventType.INCREASED_TRAITS:
                        # Require aerial drone navigation beacon + camera supervision on target task
                        new_desired = list(target_task.desired_traits)
                        new_desired[0] = 1.0
                        new_desired[2] = 20.0
                        new_desired[7] = 1.0
                        events.append(RepairEvent(
                            event_type=EventType.INCREASED_TRAITS,
                            timestamp=sim_time,
                            task_id=target_task.id,
                            details={
                                "new_desired_traits": new_desired,
                                "cause": "high_value_aerial_escort"
                            }
                        ))

        return events
