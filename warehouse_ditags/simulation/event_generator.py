"""
Disruption Event Generator Module for D-ITAGS.

Monitors real-time warehouse execution state and fires `RepairEvent` triggers:
- Deterministic events: Drone battery dropping below Return-to-Base threshold (<= 20%).
- Stochastic events: Environmental traffic congestion delays or unexpected heavy payloads.
"""

import random
from typing import List, Optional
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.scheduling.schedule import Task


class EventGenerator:
    """
    Monitors simulation conditions and generates targeted repair events.

    Attributes:
        fleet (Fleet): Fleet instance being monitored.
        enable_stochastic_events (bool): If True, occasionally introduces random delays/payload shifts.
        event_interval_sec (float): Average interval between random disruptions.
        time_until_next_event (float): Countdown timer in seconds.
    """

    def __init__(
        self,
        fleet: Fleet,
        enable_stochastic_events: bool = True,
        event_interval_sec: float = 40.0
    ):
        """
        Initializes EventGenerator.

        Args:
            fleet: Active Fleet instance.
            enable_stochastic_events: True to enable random disruptions.
            event_interval_sec: Base interval in seconds between disruptions.
        """
        self.fleet = fleet
        self.enable_stochastic_events = enable_stochastic_events
        self.event_interval_sec = event_interval_sec
        self.time_until_next_event = event_interval_sec

    def check_events(
        self,
        sim_time: float,
        dt: float,
        tasks: List[Task]
    ) -> List[RepairEvent]:
        """
        Evaluates battery levels and timers to generate pending RepairEvents.

        Args:
            sim_time: Current simulation elapsed time in seconds.
            dt: Step duration in seconds.
            tasks: List of active Task instances.

        Returns:
            List[RepairEvent]: List of triggered repair events for this time step.
        """
        events: List[RepairEvent] = []

        # 1. Deterministic event: Check Drone Low Battery (< 20%)
        for r_id, r in self.fleet.robots.items():
            if r.is_aerial and r.drone_battery is not None:
                if r.drone_battery.needs_charge() and r.state != r.state.CHARGING:
                    events.append(RepairEvent(
                        event_type=EventType.AGENT_FAILURE,
                        timestamp=sim_time,
                        robot_id=r_id,
                        details={"reason": "low_battery", "battery": r.drone_battery.battery_percentage}
                    ))

        # 2. Stochastic events for realistic disturbance modeling
        if self.enable_stochastic_events and tasks:
            self.time_until_next_event -= dt
            if self.time_until_next_event <= 0.0:
                self.time_until_next_event = random.uniform(30.0, 60.0)

                active_tasks = [t for t in tasks if not t.is_completed]
                if active_tasks:
                    target_task = random.choice(active_tasks)
                    event_choice = random.choice([
                        EventType.TASK_DELAY,
                        EventType.INCREASED_TRAITS
                    ])

                    if event_choice == EventType.TASK_DELAY:
                        events.append(RepairEvent(
                            event_type=EventType.TASK_DELAY,
                            timestamp=sim_time,
                            task_id=target_task.id,
                            details={"delay_seconds": 6.0}
                        ))
                    elif event_choice == EventType.INCREASED_TRAITS:
                        # Heavy pallet requires 650kg capacity instead of 500kg
                        new_desired = list(target_task.desired_traits)
                        new_desired[5] = 650.0  # Requires iw.hub (1000kg)
                        events.append(RepairEvent(
                            event_type=EventType.INCREASED_TRAITS,
                            timestamp=sim_time,
                            task_id=target_task.id,
                            details={"new_desired_traits": new_desired}
                        ))

        return events
