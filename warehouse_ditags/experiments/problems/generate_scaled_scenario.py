#!/usr/bin/env python3
"""
Generates the scaled warehouse problem JSON scenario without aerial drone surveillance:
- Fleet: 14 Forklifts + 14 iw.hub AMRs = 28 ground robots
- Tasks: 12 Pallets x 3 phases = 36 tasks
    * Transport: Heavy Transport (1.0) -> Forklift or iw.hub
    * Stacking:  Vertical Pallet Stacking (1.0) -> Forklift ONLY (x_{iwhub, stack} = 0)
    * Sorting:   Narrow Aisle Navigation (1.0) + Sorting (1.0) -> iw.hub ONLY (x_{fl, sort} = 0)
- Disruption: 8 of 14 forklifts fail at t = 35.0s (57% forklift loss)
- Surviving Operational Fleet: 20 robots (6 Forklifts, 14 iw.hubs)
"""

import json
import os

def generate_scaled_scenario():
    # Species definitions (Ground robots only)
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

    # Robots: 14 Forklifts + 14 iw.hubs = 28 robots
    robots = []

    # 14 Forklifts
    for i in range(14):
        x = 4.0 + (i % 7) * 2.5
        y = 36.0 if i < 7 else 40.0
        robots.append({
            "name": f"forklift_{i}",
            "species": "forklift",
            "initial_pose": [round(x, 2), round(y, 2), 0.0]
        })

    # 14 iw.hubs
    for i in range(14):
        x = 4.0 + (i % 7) * 4.0
        y = 6.0 if i < 7 else 10.0
        robots.append({
            "name": f"iwhub_{i}",
            "species": "iwhub",
            "initial_pose": [round(x, 2), round(y, 2), 0.0]
        })

    # 12 Pallets x 3 Tasks = 36 Tasks
    tasks = []
    precedence = []
    aisle_y_coords = [27.75, 23.25, 18.75, 14.25]  # Narrow aisles A, B, C, D

    for i in range(12):
        col = i % 6
        row = i // 6

        trans_id = f"transport_pallet_{i}"
        stack_id = f"stack_pallet_{i}"
        sort_id = f"sort_pallet_{i}"

        # 1. Transport: Dock -> Staging
        # Requires Ground Transporter (heavy_transport)
        dock_x = round(4.0 + col * 2.5, 2)
        dock_y = round(44.0 + row * 2.5, 2)
        staging_x = round(24.0 + col * 3.0, 2)
        staging_y = round(36.0 + row * 4.0, 2)

        tasks.append({
            "name": trans_id,
            "task_type": "transport",
            "duration": 15.0,
            "desired_traits": [0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "initial_configuration": {"x": dock_x, "y": dock_y, "yaw": 0.0},
            "terminal_configuration": {"x": staging_x, "y": staging_y, "yaw": 0.0},
            "mp_index": 0
        })

        # 2. Stacking: Vertical Stacking into Staging Slot
        # Requires Forklift (vertical_pallet_stacking) - Forklifts ONLY
        rack_x = round(staging_x + 2.0, 2)
        rack_y = round(staging_y, 2)

        tasks.append({
            "name": stack_id,
            "task_type": "stacking",
            "duration": 20.0,
            "desired_traits": [0.0, 1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "initial_configuration": {"x": staging_x, "y": staging_y, "yaw": 0.0},
            "terminal_configuration": {"x": rack_x, "y": rack_y, "yaw": 0.0},
            "mp_index": 0
        })

        # 3. Sorting: Staging Slot -> Narrow Aisles A-D
        # Requires iw.hub AMR (narrow_aisle_capable + sorting) - iw.hub ONLY
        aisle_idx = i % 4
        aisle_seg = i // 4
        dest_x = round(8.0 + aisle_seg * 14.0, 2)
        dest_y = round(aisle_y_coords[aisle_idx], 2)

        tasks.append({
            "name": sort_id,
            "task_type": "sorting",
            "duration": 25.0,
            "desired_traits": [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "initial_configuration": {"x": rack_x, "y": rack_y, "yaw": 0.0},
            "terminal_configuration": {"x": dest_x, "y": dest_y, "yaw": 0.0},
            "mp_index": 0
        })

        # Precedence edges: Transport -> Stacking -> Sorting
        precedence.append([trans_id, stack_id])
        precedence.append([stack_id, sort_id])

    # Disruption: 8 forklifts fail at t = 35.0s
    failed_forklifts = [f"forklift_{k}" for k in range(6, 14)]
    disruption = {
        "disruption_time": 35.0,
        "failed_robots": failed_forklifts,
        "failure_type": "AGENT_FAILURE",
        "description": "Catastrophic mechanical and hydraulic breakdown of 8 forklifts (forklift_6 through forklift_13) during warehouse operations."
    }

    problem = {
        "domain_name": "scaled_warehouse_ground_only",
        "description": "Scaled D-ITAGS benchmark without aerial drone surveillance: 28 robots (14 FL + 14 IW), 12 pallets (36 tasks). Explicit capability constraints: Vertical stacking (Forklift only), Narrow-aisle sorting (iw.hub only). 8 forklifts fail mid-task at t=35s.",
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
    print(f"Robots: {len(robots)} (Forklifts: 14, iw.hubs: 14)")
    print(f"Tasks: {len(tasks)} (Transport: 12, Stacking: 12, Sorting: 12)")
    print(f"Failed Forklifts: {len(failed_forklifts)} -> {failed_forklifts}")

if __name__ == "__main__":
    generate_scaled_scenario()
