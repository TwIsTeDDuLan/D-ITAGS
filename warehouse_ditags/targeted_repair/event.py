"""
Targeted Repair Event Model for D-ITAGS.

Defines the taxonomy of dynamic environmental disruptions recognized
by the D-ITAGS resilience framework (Section V, Fig. 2).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any


class EventType(Enum):
    """
    Classification of dynamic execution disturbances requiring targeted repair.
    """
    TASK_DELAY = "task_delay"              # Execution took longer than expected due to blockage/congestion
    AGENT_DEGRADED = "agent_degraded"      # Robot trait reduced (e.g. speed reduced by 50% or sensor fault)
    AGENT_FAILURE = "agent_failure"        # Robot hardware failure or battery depleted (<= 20%)
    TASK_ABORTED = "task_aborted"          # Task invalidated, cancelled, or superseded
    INCREASED_TRAITS = "increased_traits"  # Heavier pallet requiring higher lift capacity (e.g. 150kg)
    NEW_AGENT = "new_agent"                # Freshly recharged or newly spawned robot joins the fleet


@dataclass
class RepairEvent:
    """
    Concrete disruption instance passed to TargetedRepairModule.

    Attributes:
        event_type (EventType): Disruption classification.
        timestamp (float): Simulation time when the event occurred in seconds.
        task_id (Optional[str]): Affected task identifier, if task-specific.
        robot_id (Optional[str]): Affected robot identifier, if robot-specific.
        details (Dict[str, Any]): Supplementary metadata (e.g. delay_seconds, new_desired_traits).
    """
    event_type: EventType
    timestamp: float
    task_id: Optional[str] = None
    robot_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
