"""
Synthetic Warehouse Problem Generator Module for D-ITAGS.

Exports parameterized scenario JSON benchmarks complying with the official
D-ITAGS problem definition schema (species, robots, 3-phase coalition tasks,
precedence constraints, and solver parameters).
"""

import os
import json
import random
from typing import Dict, Any


def generate_warehouse_problem(
    num_drones: int = 2,
    num_forklifts: int = 4,
    num_iwhubs: int = 4,
    num_pallets: int = 4,
    use_aerial_supervision: bool = True,
    seed: int = 42,
    output_path: str = "warehouse_problem.json"
) -> Dict[str, Any]:
    """
    Constructs and saves a synthetic 3-phase warehouse logistics problem JSON.

    Args:
        num_drones: Quantity of aerial surveillance quadcopters (default 2).
        num_forklifts: Quantity of ground heavy lift forklifts (default 4).
        num_iwhubs: Quantity of narrow-aisle capable AMRs (default 4).
        num_pallets: Number of inbound pallets (each spawns Transport -> Stack -> Sort tasks).
        use_aerial_supervision: If True and num_drones > 0, includes Drone supervision traits.
        seed: Random seed for reproducible benchmark generation.
        output_path: Destination JSON file path.

    Returns:
        Dict[str, Any]: Generated problem dictionary.
    """
    rng = random.Random(seed)
    species = [
        {
            "name": "drone",
            "traits": [1.0, 3.0, 20.0, 100.0, 0.0, 0.0, 0.0, 1.0],
            "bounding_radius": 0.4,
            "speed": 3.0,
            "mp_index": 1,
            "payload_capacity": 0.0,
            "capabilities": {
                "heavy_transport": False,
                "narrow_aisle_navigation": True,
                "vertical_pallet_stacking": False,
                "sorting": False
            }
        },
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
    for i in range(num_drones):
        robots.append({"name": f"drone_{i}", "species": "drone", "initial_pose": [42.0 + (i % 4) * 4.0, 5.5, 0.0]})
    for i in range(num_forklifts):
        robots.append({"name": f"forklift_{i}", "species": "forklift", "initial_pose": [6.0 + (i % 7) * 3.0, 36.0, 0.0]})
    for i in range(num_iwhubs):
        robots.append({"name": f"iwhub_{i}", "species": "iwhub", "initial_pose": [6.0 + (i % 8) * 4.0, 9.0, 0.0]})

    tasks = []
    precedence = []
    aisle_ys = [27.75, 23.25, 18.75, 14.25]
    slot_xs = [26.0, 34.0, 42.0, 50.0]

    aerial_on = use_aerial_supervision and (num_drones > 0)

    for p in range(num_pallets):
        t_trans = f"transport_pallet_{p}"
        t_stack = f"stack_pallet_{p}"
        t_sort = f"sort_pallet_{p}"

        rx = round(rng.uniform(6.0, 18.0), 2)
        ry = round(rng.uniform(41.0, 46.0), 2)
        sx = slot_xs[p % len(slot_xs)]
        sy = 40.0
        drop_x = round(sx - 1.8, 2)
        ax = round(rng.uniform(9.0, 50.0), 2)
        if abs(ax - 15.0) < 2.2 or abs(ax - 45.0) < 2.2:
            ax = round(ax + 3.0, 2)
        ay = aisle_ys[p % len(aisle_ys)]

        tasks.append({
            "name": t_trans,
            "task_type": "transport",
            "duration": 13.0,
            "desired_traits": [0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "initial_configuration": {"x": rx, "y": ry, "yaw": 0.0},
            "terminal_configuration": {"x": drop_x, "y": sy, "yaw": 0.0},
            "mp_index": 0
        })

        stack_traits = [1.0, 1.5, 20.0, 0.0, 0.0, 1.0, 0.0, 0.0] if aerial_on else [0.0, 1.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        tasks.append({
            "name": t_stack,
            "task_type": "stacking",
            "duration": 15.0,
            "desired_traits": stack_traits,
            "initial_configuration": {"x": drop_x, "y": sy, "yaw": 0.0},
            "terminal_configuration": {"x": sx, "y": sy, "yaw": 0.0},
            "mp_index": 0
        })

        sort_traits = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0] if aerial_on else [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        tasks.append({
            "name": t_sort,
            "task_type": "sorting",
            "duration": 17.0,
            "desired_traits": sort_traits,
            "initial_configuration": {"x": sx, "y": sy, "yaw": 0.0},
            "terminal_configuration": {"x": ax, "y": ay, "yaw": 0.0},
            "mp_index": 0
        })

        precedence.append([t_trans, t_stack])
        precedence.append([t_stack, t_sort])

    problem = {
        "domain_name": "warehouse_synthetic",
        "map_file": "warehouse_map.pgm",
        "aerial_map_file": "warehouse_map_aerial.pgm",
        "species": species,
        "robots": robots,
        "tasks": tasks,
        "precedence_constraints": precedence,
        "itags_parameters": {"alpha": 0.3, "max_iterations": 500},
        "scheduler_parameters": {"solver": "gurobi", "time_limit": 1.0}
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(problem, f, indent=2)

    return problem
