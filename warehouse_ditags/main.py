"""
Unified Command-Line Interface (CLI) Entry Point for D-ITAGS.

Execution Modes:
1. `--gui`: Launches the interactive Pygame 2D visualizer with side telemetry inspector.
2. `--experiment`: Executes D-ITAGS coalition benchmark, AGENT_FAILURE targeted repair,
   and exports the schedule Gantt chart + 2D spatial PRM trajectory map.
3. `--disruption-benchmark`: Runs the scaled multi-wave forklift disruption & adaptive
   role reallocation evaluation suite and exports comparative dashboards.
4. `--record-demo`: Renders an animated GIF replay and 2x2 visual progression storyboard
   offscreen using the upgraded continuous SE(2) simulator.
5. `--headless`: Fast headless continuous simulation execution for CI or regression testing.
6. `--generate`: Generates parameterized scenario JSON benchmark files.
"""

import os
import sys
import argparse
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.experiments.ditags_problem_alt import run_ditags_experiment
from warehouse_ditags.experiments.problem_generator import generate_warehouse_problem


def run_gui_simulation(duration_sec: float = 600.0) -> None:
    """Runs the real-time interactive Pygame visualizer."""
    import pygame
    from warehouse_ditags.visualization.warehouse_renderer import WarehouseRenderer

    print("\nStarting D-ITAGS Interactive Warehouse Simulation...")
    sim = WarehouseSimulator()

    for _ in range(3):
        pallet = sim.pallet_stream.step(dt=100.0)
        if pallet:
            sim.pallets.append(pallet)
            sim._create_tasks_for_pallet(pallet)

    sim.solve_initial_allocation()
    print("Initial coalition task allocation and schedule calculated!")

    renderer = WarehouseRenderer(sim, offscreen=False)
    running = True
    clock = pygame.time.Clock()
    target_fps = 30
    base_dt = 1.0 / target_fps

    start_wall_time = time.time()
    try:
        while running and (time.time() - start_wall_time < duration_sec):
            running = renderer.handle_events()
            if not renderer.paused:
                sim.step(base_dt * renderer.speed_multiplier)
            renderer.render()
            clock.tick(target_fps)
    finally:
        pygame.quit()
        print("\nSimulation session concluded.")


def run_headless_simulation(steps: int = 150, dt: float = 0.5) -> None:
    """Runs headless continuous SE(2) simulation without graphical display."""
    print(f"\nRunning Headless D-ITAGS Simulation ({steps} steps, dt={dt}s)...")
    sim = WarehouseSimulator()

    for _ in range(3):
        pallet = sim.pallet_stream.step(dt=100.0)
        if pallet:
            sim.pallets.append(pallet)
            sim._create_tasks_for_pallet(pallet)

    sim.solve_initial_allocation()

    for s in range(steps):
        sim.step(dt)
        if s % 25 == 0 or s == steps - 1:
            node = sim.current_allocation_node
            ms = node.schedule.makespan if (node and node.schedule) else 0.0
            print(
                f"  Step {s:3d} | SimTime: {sim.sim_time:5.1f}s | Total Tasks: {len(sim.tasks):2d} | "
                f"Completed: {sim.completed_tasks_count:2d} | Makespan C(σ): {ms:5.1f}s | Repairs: {sim.repair_count}"
            )

    print("Headless simulation completed successfully.\n")


def main() -> None:
    """CLI argument parsing and main execution dispatch."""
    parser = argparse.ArgumentParser(description="D-ITAGS Warehouse Multi-Robot Simulation")
    parser.add_argument("--gui", action="store_true", help="Launch real-time Pygame GUI visualizer")
    parser.add_argument("--headless", action="store_true", help="Run headless continuous simulation in terminal")
    parser.add_argument("--experiment", action="store_true", help="Run D-ITAGS coalition benchmark experiment")
    parser.add_argument(
        "--disruption-benchmark", action="store_true",
        help="Run forklift disruption & adaptive role reallocation benchmarks"
    )
    parser.add_argument(
        "--record-demo", action="store_true",
        help="Record offscreen animated GIF replay & 2x2 visual storyboard"
    )
    parser.add_argument("--generate", action="store_true", help="Generate a synthetic warehouse problem JSON")
    parser.add_argument("--problem", type=str, default=None, help="Path to problem JSON file")
    parser.add_argument("--steps", type=int, default=150, help="Number of headless simulation steps")

    args = parser.parse_args()

    default_problem = os.path.join(SCRIPT_DIR, "config", "warehouse_domain.json")
    problem_path = args.problem or default_problem

    if args.generate:
        out_file = os.path.join(SCRIPT_DIR, "experiments", "problems", "synthetic_warehouse.json")
        generate_warehouse_problem(output_path=out_file)
        print(f"Problem file generated at: {out_file}")

    elif args.disruption_benchmark:
        from warehouse_ditags.experiments.forklift_disruption_experiment import run_forklift_disruption_experiment
        from warehouse_ditags.experiments.scaled_forklift_disruption_experiment import run_scaled_experiment

        p24 = os.path.join(SCRIPT_DIR, "experiments", "problems", "forklift_disruption_scenario.json")
        p28 = os.path.join(SCRIPT_DIR, "experiments", "problems", "scaled_disruption_scenario.json")
        run_forklift_disruption_experiment(p24)
        run_scaled_experiment(p28)

    elif args.record_demo:
        from warehouse_ditags.visualization.simulation_recorder import record_warehouse_simulation_demo
        print("\nRecording continuous SE(2) warehouse simulation replay & storyboard...")
        gif_path, board_path = record_warehouse_simulation_demo()
        print(f"  -> Animated GIF saved to: {gif_path}")
        print(f"  -> Storyboard PNG saved to: {board_path}\n")

    elif args.experiment:
        out_gantt = os.path.join(SCRIPT_DIR, "experiments", "results", "gantt_chart.png")
        run_ditags_experiment(problem_path, output_gantt_path=out_gantt)

    elif args.headless:
        run_headless_simulation(steps=args.steps)

    elif args.gui:
        run_gui_simulation()

    else:
        print("No mode specified. Running D-ITAGS coalition benchmark experiment by default...")
        out_gantt = os.path.join(SCRIPT_DIR, "experiments", "results", "gantt_chart.png")
        run_ditags_experiment(problem_path, output_gantt_path=out_gantt)


if __name__ == "__main__":
    main()
