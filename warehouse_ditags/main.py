"""
Unified Command-Line Interface (CLI) Entry Point for D-ITAGS.

Execution Modes:
1. `--gui`: Launches the interactive Pygame 2D visualizer with live HUD metrics.
2. `--experiment`: Executes D-ITAGS GBFS benchmark, AGENT_FAILURE disruption, targeted repair,
   and exports the schedule Gantt chart.
3. `--headless`: Fast headless execution for CI testing or automated regression.
4. `--generate`: Generates parameterized scenario JSON benchmark files.
"""

import os
import sys
import argparse
import time

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.robots.fleet import create_default_fleet
from warehouse_ditags.experiments.ditags_problem_alt import run_ditags_experiment
from warehouse_ditags.experiments.problem_generator import generate_warehouse_problem


def run_gui_simulation(config_path: str = None, duration_sec: float = 300.0) -> None:
    """
    Runs the real-time interactive Pygame visualizer.

    Args:
        config_path: Optional path to problem JSON scenario.
        duration_sec: Session duration limit in seconds.
    """
    import pygame
    from warehouse_ditags.visualization.warehouse_renderer import WarehouseRenderer

    print("\nStarting D-ITAGS Interactive Warehouse Simulation...")
    sim = WarehouseSimulator()

    # Pre-populate initial tasks from stream or domain
    for _ in range(3):
        pallet = sim.pallet_stream.step(dt=100.0)
        if pallet:
            sim.pallets.append(pallet)
            sim._create_tasks_for_pallet(pallet)

    sim.solve_initial_allocation()
    print("Initial task allocation and schedule calculated!")

    renderer = WarehouseRenderer(sim)
    running = True
    clock = pygame.time.Clock()
    target_fps = 30
    dt = 1.0 / target_fps

    start_wall_time = time.time()
    try:
        while running and (time.time() - start_wall_time < duration_sec):
            running = renderer.handle_events()
            sim.step(dt)
            renderer.render()
            clock.tick(target_fps)
    finally:
        pygame.quit()
        print("\nSimulation session concluded.")


def run_headless_simulation(steps: int = 100, dt: float = 0.5) -> None:
    """
    Runs headless simulation without graphical display (useful for CI/testing).

    Args:
        steps: Total discrete simulation steps to step forward.
        dt: Elapsed time step duration in seconds.
    """
    print(f"\nRunning Headless D-ITAGS Simulation ({steps} steps, dt={dt}s)...")
    sim = WarehouseSimulator()

    # Add initial pallets
    for _ in range(3):
        pallet = sim.pallet_stream.step(dt=100.0)
        if pallet:
            sim.pallets.append(pallet)
            sim._create_tasks_for_pallet(pallet)

    sim.solve_initial_allocation()

    for s in range(steps):
        sim.step(dt)
        if s % 20 == 0:
            print(f"  Step {s:3d} | SimTime: {sim.sim_time:5.1f}s | Active Tasks: {len(sim.tasks)} | "
                  f"Completed: {sim.completed_tasks_count} | Repairs: {sim.repair_count}")

    print("Headless simulation completed successfully.\n")


def main() -> None:
    """CLI argument parsing and main execution dispatch."""
    parser = argparse.ArgumentParser(description="D-ITAGS Warehouse Multi-Robot Simulation")
    parser.add_argument("--gui", action="store_true", help="Launch real-time Pygame GUI visualizer")
    parser.add_argument("--headless", action="store_true", help="Run headless simulation in terminal")
    parser.add_argument("--experiment", action="store_true", help="Run D-ITAGS benchmark experiment")
    parser.add_argument("--generate", action="store_true", help="Generate a synthetic warehouse problem JSON")
    parser.add_argument("--problem", type=str, default=None, help="Path to problem JSON file")
    parser.add_argument("--steps", type=int, default=100, help="Number of headless simulation steps")

    args = parser.parse_args()

    default_problem = os.path.join(SCRIPT_DIR, "config", "warehouse_domain.json")
    problem_path = args.problem or default_problem

    if args.generate:
        out_file = os.path.join(SCRIPT_DIR, "experiments", "problems", "synthetic_warehouse.json")
        generate_warehouse_problem(output_path=out_file)
        print(f"Problem file generated at: {out_file}")

    elif args.experiment:
        out_gantt = os.path.join(SCRIPT_DIR, "experiments", "results", "gantt_chart.png")
        run_ditags_experiment(problem_path, output_gantt_path=out_gantt)

    elif args.headless:
        run_headless_simulation(steps=args.steps)

    elif args.gui:
        run_gui_simulation()

    else:
        # Default behavior: run experiment first to verify correctness
        print("No mode specified. Running D-ITAGS benchmark experiment by default...")
        out_gantt = os.path.join(SCRIPT_DIR, "experiments", "results", "gantt_chart.png")
        run_ditags_experiment(problem_path, output_gantt_path=out_gantt)


if __name__ == "__main__":
    main()
