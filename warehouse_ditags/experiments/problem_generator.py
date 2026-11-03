"""
Synthetic Warehouse Problem Generator Module for D-ITAGS.

Exports parameterized scenario JSON benchmarks complying with the official
D-ITAGS problem definition schema (species, robots, tasks, precedence constraints,
and solver parameters).
"""

import os
import json
import random
from typing import Dict, Any


def generate_warehouse_problem(
    num_drones: int = 2,
    num_forklifts: int = 3,
    num_iwhubs: int = 4,
    num_tasks: int = 8,
    output_path: str = "warehouse_problem.json"
) -> Dict[str, Any]:
    """
    Constructs and saves a synthetic warehouse logistics problem JSON.

    Args:
        num_drones: Quantity of aerial surveillance quadcopters (default 2).
        num_forklifts: Quantity of ground heavy lift forklifts (default 3).
        num_iwhubs: Quantity of narrow-aisle capable AMRs (default 4).
        num_tasks: Total number of tasks to generate (must be even, grouped into stage+store pairs).
        output_path: Destination JSON file path.

    Returns:
        Dict[str, Any]: Generated problem dictionary.
    """
    species = [
        {
            "name": "drone",
            "traits": [1.0, 3.0, 20.0, 100.0, 0.0, 0.0, 0.0, 1.0],
            "bounding_radius": 0.4,
            "speed": 3.0,
            "mp_index": 1
        },
        {
            "name": "forklift",
            "traits": [0.0, 1.5, 0.0, 0.0, 8.0, 500.0, 0.0, 0.0],
            "bounding_radius": 0.9,
            "speed": 1.5,
            "mp_index": 0
        },
        {
            "name": "iwhub",
            "traits": [0.0, 2.2, 0.0, 0.0, 8.0, 1000.0, 1.0, 0.0],
            "bounding_radius": 0.6,
            "speed": 2.2,
            "mp_index": 0
        }
    ]

    robots = []
    for i in range(num_drones):
        robots.append({"name": f"drone_{i}", "species": "drone", "initial_pose": [40.0 + i * 4.0, 5.0, 0.0]})
    for i in range(num_forklifts):
        robots.append({"name": f"forklift_{i}", "species": "forklift", "initial_pose": [15.0 + i * 4.0, 36.0, 0.0]})
    for i in range(num_iwhubs):
        robots.append({"name": f"iwhub_{i}", "species": "iwhub", "initial_pose": [8.0 + i * 5.0, 10.0, 0.0]})

    tasks = []
    precedence = []

    # Generate pairwise pallet tasks (Phase 1: Stage pallet, Phase 2: Store in rack)
    num_pairs = num_tasks // 2
    aisle_ys = [28.0, 23.5, 19.0, 14.5]

    for p in range(num_pairs):
        t1_name = f"task_stage_pallet_{p}"
        t2_name = f"task_store_pallet_{p}"

        rx = random.uniform(6.0, 18.0)
        ry = random.uniform(38.0, 46.0)
        sx = random.uniform(26.0, 50.0)
        sy = 40.0
        ax = random.uniform(10.0, 50.0)
        ay = random.choice(aisle_ys)

        tasks.append({
            "name": t1_name,
            "duration": 12.0,
            "desired_traits": [1.0, 1.5, 20.0, 0.0, 8.0, 100.0, 0.0, 1.0],
            "initial_configuration": {"x": rx, "y": ry, "yaw": 0.0},
            "terminal_configuration": {"x": sx, "y": sy, "yaw": 0.0},
            "mp_index": 0
        })

        tasks.append({
            "name": t2_name,
            "duration": 18.0,
            "desired_traits": [1.0, 2.0, 20.0, 0.0, 8.0, 100.0, 1.0, 1.0],
            "initial_configuration": {"x": sx, "y": sy, "yaw": 0.0},
            "terminal_configuration": {"x": ax, "y": ay, "yaw": 0.0},
            "mp_index": 0
        })

        precedence.append([t1_name, t2_name])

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
