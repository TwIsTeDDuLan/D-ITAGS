"""
D-ITAGS Benchmark Experiment & Targeted Repair Evaluation Runner.

Loads problem instances, runs initial GBFS allocation search, injects dynamic
disruptions (e.g. AGENT_FAILURE), benchmarks repair execution speedup against
full replanning, and generates Matplotlib Gantt chart and spatial trajectory artifacts.
"""

import os
import json
import time
from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.robots.species import Species
from warehouse_ditags.scheduling.schedule import Task
from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
from warehouse_ditags.visualization.stats_plotter import (
    plot_gantt_chart,
    plot_warehouse_spatial_trajectories,
)


def run_ditags_experiment(
    problem_json_path: str,
    output_gantt_path: str = "experiments/results/gantt_chart.png"
) -> None:
    """
    Executes benchmark evaluation on a problem scenario file.
    """
    with open(problem_json_path, "r") as f:
        problem = json.load(f)

    print("\n=======================================================")
    print(f"  D-ITAGS Experiment: {problem.get('domain_name', 'Warehouse')}")
    print("=======================================================")

    # 1. Build Fleet with capabilities & payload capacity
    species_dict = {}
    for sp in problem["species"]:
        species_dict[sp["name"]] = Species(
            name=sp["name"],
            traits=sp["traits"],
            bounding_radius=sp["bounding_radius"],
            speed=sp["speed"],
            mp_index=sp["mp_index"],
            payload_capacity=sp.get("payload_capacity", 0.0),
            capabilities=sp.get("capabilities", {})
        )

    fleet = Fleet(species_dict)
    for r in problem["robots"]:
        pose = r.get("initial_pose", [10.0, 10.0, 0.0])
        fleet.add_robot(r["species"], x=pose[0], y=pose[1], yaw=pose[2], robot_id=r["name"])

    print(f"Loaded Fleet: {len(fleet.robots)} robots across {len(species_dict)} species.")

    # 2. Build Simulator
    alpha = problem.get("itags_parameters", {}).get("alpha", 0.3)
    sim = WarehouseSimulator(fleet=fleet, alpha=alpha)

    # 3. Load Tasks & Precedence
    for t_data in problem["tasks"]:
        init_cfg = t_data["initial_configuration"]
        term_cfg = t_data["terminal_configuration"]
        task = Task(
            id=t_data["name"],
            name=t_data["name"],
            duration=t_data["duration"],
            desired_traits=t_data["desired_traits"],
            initial_pose=(init_cfg["x"], init_cfg["y"], init_cfg.get("yaw", 0.0)),
            terminal_pose=(term_cfg["x"], term_cfg["y"], term_cfg.get("yaw", 0.0)),
            mp_index=t_data.get("mp_index", 0),
            task_type=t_data.get("task_type", "")
        )
        sim.add_task(task)

    for p in problem.get("precedence_constraints", []):
        sim.add_precedence(p[0], p[1])

    print(f"Loaded Tasks: {len(sim.tasks)} tasks with {len(sim.precedence_constraints)} precedence constraints.")

    # 4. Initial D-ITAGS Search
    print("\n[Step 1] Running Initial D-ITAGS GBFS Allocation Search...")
    sim.gbfs.reset_stats()
    sim.scheduler.reset_stats()
    t0 = time.time()
    sim.solve_initial_allocation()
    init_time = time.time() - t0

    node = sim.current_allocation_node
    if node and node.schedule:
        print("  -> Initial Allocation Complete!")
        print(f"  -> Makespan C(σ):  {node.schedule.makespan:.2f} s")
        print(f"  -> Search Time:    {init_time:.4f} s ({sim.gbfs.nodes_expanded} nodes, {sim.scheduler.milp_calls} MILP solves)")
        print(f"  -> Final APR:      {node.apr:.4f}")
        print(f"  -> Final NSQ:      {node.nsq:.4f}")
        print(f"  -> Final TETAQ:    {node.tetaq:.4f}")
    else:
        print("  -> Initial Allocation failed to find valid schedule.")
        return

    # 5. Targeted Repair Benchmark (Simulate Agent Failure at t=15.0s)
    disrupt_t = 15.0
    drone_robots = sim.fleet.get_robots_by_species("drone")
    failed_ids = []
    if drone_robots:
        target_robot = drone_robots[0].id
        print(f"\n[Step 2] Simulating Dynamic AGENT_FAILURE Event ({target_robot} battery exhausted at t={disrupt_t:.1f}s)...")
        failed_ids = [target_robot]
        # Lock tasks already completed prior to t=15.0s
        for t in sim.tasks:
            et = node.schedule.task_end_times.get(t.id, 0.0)
            st = node.schedule.task_start_times.get(t.id, 0.0)
            if et <= disrupt_t:
                t.is_completed = True
                t.locked_start_time = st

        event = RepairEvent(
            event_type=EventType.AGENT_FAILURE,
            timestamp=disrupt_t,
            robot_id=target_robot,
            details={"reason": "simulated_exhaustion"}
        )

        sim.gbfs.reset_stats()
        sim.scheduler.reset_stats()
        sim.scheduler.current_time = disrupt_t
        t_rep_start = time.time()
        repaired_node = sim.repair_module.handle_event(
            event, sim.tasks, sim.precedence_constraints, node
        )
        repair_time = time.time() - t_rep_start

        print(f"  -> Targeted Repair Complete in: {repair_time:.4f} s ({sim.gbfs.nodes_expanded} nodes, {sim.scheduler.milp_calls} MILP solves)")
        if repaired_node and repaired_node.schedule:
            print(f"  -> Repaired Makespan C(σ):      {repaired_node.schedule.makespan:.2f} s")
            print(f"  -> Speedup vs Initial Search:   {init_time / max(repair_time, 1e-5):.1f}x faster!")

        node = repaired_node

    # 6. Plot Gantt Chart & Spatial Warehouse Trajectory Map
    if node and node.schedule:
        print(f"\n[Step 3] Exporting Schedule Gantt Chart to: {output_gantt_path}")
        plot_gantt_chart(
            node.schedule,
            sim.tasks,
            output_path=output_gantt_path,
            fleet=sim.fleet,
            failed_robots=failed_ids,
            disruption_time=disrupt_t if failed_ids else None,
            title=f"D-ITAGS Multi-Robot Coalition Schedule ({problem.get('domain_name', 'Warehouse')})"
        )
        spatial_path = os.path.join(
            os.path.dirname(output_gantt_path),
            "warehouse_spatial_trajectories.png"
        )
        plot_warehouse_spatial_trajectories(
            warehouse_map=sim.warehouse_map,
            fleet=sim.fleet,
            prm_planner=sim.prm_planner,
            schedule=node.schedule,
            tasks=sim.tasks,
            output_path=spatial_path,
            failed_robots=failed_ids,
            title="D-ITAGS Continuous SE(2) Warehouse Floorplan & Coalition PRM Trajectories"
        )
        print(f"  -> Spatial Trajectory Map exported to: {spatial_path}")

    print("\n=======================================================")
    print("  D-ITAGS Experiment Finished Successfully.")
    print("=======================================================\n")
