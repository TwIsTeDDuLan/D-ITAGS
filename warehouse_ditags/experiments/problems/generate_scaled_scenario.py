#!/usr/bin/env python3
"""
Generates the scaled warehouse problem JSON scenario without aerial drone surveillance:
- Fleet: 14 Forklifts + 14 iw.hub AMRs = 28 ground robots
- Tasks: 12 Pallets x 3 phases = 36 tasks across 2 inbound receiving waves:
    * Wave 1 (Pallets 0-5): Arrives at t = 0.0s
    * Wave 2 (Pallets 6-11): Arrives at t = 28.0s
    * Phases:
        1. Transport: Heavy Transport (1.0) -> Forklift or iw.hub
        2. Stacking:  Vertical Pallet Stacking (1.0) -> Forklift ONLY (x_{iwhub, stack} = 0)
        3. Sorting:   Narrow Aisle Navigation (1.0) + Sorting (1.0) -> iw.hub ONLY (x_{fl, sort} = 0)
- Disruption: 8 of 14 forklifts fail at t = 35.0s (57% forklift loss) while Wave 1 is stacking
  and Wave 2 is entering transport/stacking.
- Surviving Operational Fleet: 20 robots (6 Forklifts, 14 iw.hubs)
"""

import json
import os


def generate_scaled_scenario():
    species = [
        {
            "name": "forklift",
            "traits": [0.0, 1.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            "bounding_radius": 0.9,
            "speed": 1.5,
            "mp_index": 0,
            "payload_capacity": 500.0,
            "capabilities": {
                "heavy_transport": True,
                "narrow_aisle_navigation": False,
                "vertical_pallet_stacking": True,
                "sorting": False
            }
        },
        {
            "name": "iwhub",
            "traits": [0.0, 2.2, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            "bounding_radius": 0.6,
            "speed": 2.2,
            "mp_index": 0,
            "payload_capacity": 1000.0,
            "capabilities": {
                "heavy_transport": True,
                "narrow_aisle_navigation": True,
                "vertical_pallet_stacking": False,
                "sorting": True
            }
        }
    ]

    robots = []
    # 14 Forklifts positioned in Receiving/Staging wide bays
    for i in range(14):
        x = 4.0 + (i % 7) * 2.5
        y = 35.5 if i < 7 else 39.5
        robots.append({
            "name": f"forklift_{i}",
            "species": "forklift",
            "initial_pose": [round(x, 2), round(y, 2), 0.0]
        })

    # 14 iw.hubs positioned in Delivery / Aisle southern staging corridor
    for i in range(14):
        x = 4.0 + (i % 7) * 4.2
        y = 6.0 if i < 7 else 9.5
        robots.append({
            "name": f"iwhub_{i}",
            "species": "iwhub",
            "initial_pose": [round(x, 2), round(y, 2), 0.0]
        })

    tasks = []
    precedence = []
    aisle_y_coords = [27.75, 23.25, 18.75, 14.25]  # Narrow aisles A, B, C, D

    for i in range(12):
        col = i % 6
        row = i // 6
        # Staggered inbound dock arrival waves: Wave 1 @ 0.0s, Wave 2 @ 20.0s, Wave 3 @ 38.0s
        release_t = 0.0 if i < 4 else (20.0 if i < 8 else 38.0)

        trans_id = f"transport_pallet_{i}"
        stack_id = f"stack_pallet_{i}"
        sort_id = f"sort_pallet_{i}"

        dock_x = round(4.5 + col * 2.5, 2)
        dock_y = round(43.5 + row * 2.5, 2)
        staging_x = round(24.0 + col * 4.5, 2)
        staging_y = round(35.5 + row * 5.5, 2)
        # Ensure clearance from columns at (45.0, 40.0)
        if abs(staging_x - 45.0) < 2.2 and abs(staging_y - 40.0) < 2.2:
            staging_x = round(staging_x + 2.5, 2)

        rack_x = round(min(55.5, staging_x + 2.0), 2)
        rack_y = round(staging_y, 2)
        if abs(rack_x - 45.0) < 2.2 and abs(rack_y - 40.0) < 2.2:
            rack_x = round(rack_x + 2.5, 2)

        # 1. Transport: Dock -> Staging
        tasks.append({
            "name": trans_id,
            "task_type": "transport",
            "release_time": release_t,
            "duration": 15.0,
            "desired_traits": [0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "initial_configuration": {"x": dock_x, "y": dock_y, "yaw": 0.0},
            "terminal_configuration": {"x": staging_x, "y": staging_y, "yaw": 0.0},
            "mp_index": 0
        })

        # 2. Stacking: Vertical Stacking into Staging Slot (Forklifts ONLY)
        tasks.append({
            "name": stack_id,
            "task_type": "stacking",
            "release_time": release_t,
            "duration": 20.0,
            "desired_traits": [0.0, 1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "initial_configuration": {"x": staging_x, "y": staging_y, "yaw": 0.0},
            "terminal_configuration": {"x": rack_x, "y": rack_y, "yaw": 0.0},
            "mp_index": 0
        })

        # 3. Sorting: Staging Slot -> Narrow Aisles A-D (iw.hub ONLY)
        aisle_idx = i % 4
        aisle_seg = i // 4
        dest_x = round(9.0 + aisle_seg * 14.0, 2)
        dest_y = round(aisle_y_coords[aisle_idx], 2)

        tasks.append({
            "name": sort_id,
            "task_type": "sorting",
            "release_time": release_t,
            "duration": 22.0,
            "desired_traits": [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "initial_configuration": {"x": rack_x, "y": rack_y, "yaw": 0.0},
            "terminal_configuration": {"x": dest_x, "y": dest_y, "yaw": 0.0},
            "mp_index": 0
        })

        precedence.append([trans_id, stack_id])
        precedence.append([stack_id, sort_id])

    failed_forklifts = [f"forklift_{k}" for k in range(6, 14)]
    disruption = {
        "disruption_time": 35.0,
        "failed_robots": failed_forklifts,
        "failure_type": "AGENT_FAILURE",
        "description": "Catastrophic mechanical and hydraulic breakdown of 8 forklifts (forklift_6 through forklift_13) at t=35.0s during active multi-wave warehouse operations."
    }

    problem = {
        "domain_name": "scaled_warehouse_ground_only",
        "description": "Scaled D-ITAGS benchmark: 28 ground robots (14 FL + 14 IW), 12 pallets across 2 waves (36 tasks). Explicit capability constraints: Vertical stacking (Forklift only), Narrow-aisle sorting (iw.hub only). 8 forklifts fail at t=35s.",
        "map_file": "warehouse_map.pgm",
        "aerial_map_file": "warehouse_map_aerial.pgm",
        "motion_planners": [
            {"index": 0, "type": "ground_prm", "timeout": 0.005, "simplify": True},
            {"index": 1, "type": "aerial_prm", "timeout": 0.002, "simplify": True}
        ],
        "species": species,
        "robots": robots,
        "tasks": tasks,
        "precedence_constraints": precedence,
        "disruption_scenario": disruption
    }

    out_path = os.path.join(os.path.dirname(__file__), "scaled_disruption_scenario.json")
    with open(out_path, "w") as f:
        json.dump(problem, f, indent=2)
    print(f"Generated {out_path}")


if __name__ == "__main__":
    generate_scaled_scenario()
