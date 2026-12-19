"""
Headless Offscreen Simulation Replay Recorder & Visual Storyboard Exporter for D-ITAGS.

Runs the full continuous SE(2) warehouse simulator with heterogeneous coalitions
(Forklifts, iw.hub AMRs, Aerial Drones), injects mid-shift forklift mechanical failures,
triggers Bottleneck-Aware Adaptive Role Reallocation & Targeted Repair, and exports:
1. Smooth animated GIF replay (`warehouse_simulation_demo.gif`)
2. High-resolution 2x2 annotated visual progression storyboard (`warehouse_simulation_storyboard.png`)
"""

import os
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.robots.fleet import create_default_fleet
from warehouse_ditags.environment.pallet import Pallet, PalletColor, PalletState
from warehouse_ditags.visualization.warehouse_renderer import WarehouseRenderer


def record_warehouse_simulation_demo(
    output_dir: Optional[str] = None,
    total_sim_sec: float = 124.0,
    dt: float = 0.5,
    frame_stride: int = 3
) -> Tuple[str, str]:
    """
    Executes a continuous warehouse simulation session offscreen and saves GIF + 2x2 Storyboard PNG.

    Scenario Progression:
    - t = 0.0s:  Fleet of 4 Forklifts, 5 iw.hub AMRs, and 2 Aerial Drones initialized with 4 Wave-1 pallets.
    - t = 18.0s: Wave-2 inbound pallets (including 150kg Heavy Red Pallet) arrive at Receiving Dock.
    - t = 26.0s: Major disruption! 3 of 4 Forklifts suffer hydraulic breakdown -> Bottleneck-Aware Adaptive
                 Role Reallocation shifts flexible iw.hub AMRs onto Dock->Staging transport while surviving
                 Forklift specializes on Vertical Stacking.
    - t = 48.0s: Drone 0 drops to RTB battery threshold (18%) -> flies to inductive wireless pad to recharge
                 while Drone 1 covers aerial coalition supervision via Targeted Repair.
    - t = 92.0s: Pallets stacked and sorted across Narrow Aisles A-D.

    Returns:
        Tuple[str, str]: (gif_path, storyboard_png_path)
    """
    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experiments", "results"
        )
    os.makedirs(output_dir, exist_ok=True)

    fleet = create_default_fleet(drone_count=2, forklift_count=4, iwhub_count=5)
    sim = WarehouseSimulator(
        fleet=fleet,
        alpha=0.3,
        use_aerial_supervision=True,
        enable_dynamic_arrivals=False,
        enable_stochastic_events=False
    )

    # Seed Wave 1 inbound pallets at Receiving Dock
    initial_specs = [
        ("pallet_1", 100.0, PalletColor.BLUE, 7.0, 44.5),
        ("pallet_2", 150.0, PalletColor.RED, 11.0, 44.5),
        ("pallet_3", 100.0, PalletColor.GREEN, 15.0, 44.5),
        ("pallet_4", 100.0, PalletColor.BLUE, 9.0, 41.0),
    ]
    for pid, wt, col, px, py in initial_specs:
        p = Pallet(id=pid, weight=wt, color=col, current_x=px, current_y=py, state=PalletState.ARRIVED)
        sim.pallets.append(p)
        sim._create_tasks_for_pallet(p)

    sim.solve_initial_allocation()

    renderer = WarehouseRenderer(sim, offscreen=True)
    gif_frames: List[Image.Image] = []
    keyframes: List[Tuple[str, np.ndarray]] = []

    wave2_injected = False
    disruption_injected = False
    drone_rtb_injected = False

    captured_stages = [False, False, False, False]
    total_steps = int(round(total_sim_sec / dt))

    for step_idx in range(total_steps + 1):
        t_now = sim.sim_time

        # Wave 2 pallets arrive at t = 32.0s (once Wave 1 pallets are stacked & entering narrow aisles)
        if not wave2_injected and t_now >= 32.0:
            wave2_injected = True
            for pid, wt, col, px, py in [
                ("pallet_5", 150.0, PalletColor.RED, 7.5, 43.0),
                ("pallet_6", 100.0, PalletColor.GREEN, 13.5, 43.0),
            ]:
                p = Pallet(id=pid, weight=wt, color=col, current_x=px, current_y=py, state=PalletState.ARRIVED)
                sim.pallets.append(p)
                sim._create_tasks_for_pallet(p)
            sim._dispatch_robot_routes()

        # Catastrophic Forklift Disruption at t = 38.0s (3 of 4 forklifts fail!)
        if not disruption_injected and t_now >= 38.0:
            disruption_injected = True
            sim.trigger_forklift_disruption(num_failures=3, use_adaptive_reallocation=True)

        # Drone 0 Low Battery RTB at t = 64.0s
        if not drone_rtb_injected and t_now >= 64.0:
            drone_rtb_injected = True
            drones = sim.fleet.get_robots_by_species("drone")
            if drones and drones[0].drone_battery:
                drones[0].drone_battery.battery_percentage = 18.5

        renderer.render()

        if step_idx % frame_stride == 0:
            rgb = renderer.capture_frame_rgb()
            pil_img = Image.fromarray(rgb).resize((1050, 690), Image.Resampling.LANCZOS)
            gif_frames.append(pil_img.quantize(colors=192, method=Image.Quantize.MEDIANCUT))

        # Capture 4 crisp high-res storyboard keyframes
        if not captured_stages[0] and t_now >= 8.0:
            captured_stages[0] = True
            keyframes.append((
                "Stage 1 (t = 8.0s): Initial Heterogeneous Coalition Dispatch & PRM Routing",
                renderer.capture_frame_rgb()
            ))
        elif not captured_stages[1] and t_now >= 31.0:
            captured_stages[1] = True
            keyframes.append((
                "Stage 2 (t = 31.0s): Vertical Pallet Stacking + Aerial Camera Inspection",
                renderer.capture_frame_rgb()
            ))
        elif not captured_stages[2] and t_now >= 43.0:
            captured_stages[2] = True
            keyframes.append((
                "Stage 3 (t = 43.0s): 3 Forklifts Fail -> Adaptive Role Shift (iw.hubs Take Transport)",
                renderer.capture_frame_rgb()
            ))
        elif not captured_stages[3] and t_now >= 114.0:
            captured_stages[3] = True
            keyframes.append((
                "Stage 4 (t = 114.0s): Narrow-Aisle Sorting Completion & Drone Inductive Recharging",
                renderer.capture_frame_rgb()
            ))

        sim.step(dt)

    gif_path = os.path.join(output_dir, "warehouse_simulation_demo.gif")
    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=110,
            loop=0,
            optimize=True
        )

    storyboard_path = os.path.join(output_dir, "warehouse_simulation_storyboard.png")
    if len(keyframes) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(18, 12.2), facecolor="#0F172A")
        fig.suptitle(
            "D-ITAGS Continuous SE(2) Warehouse Simulation — Disruption & Adaptive Role Reallocation Progression",
            fontsize=15, fontweight="bold", color="#F8FAFC", y=0.98
        )
        for ax, (stage_title, frame_rgb) in zip(axes.flat, keyframes):
            ax.imshow(frame_rgb)
            ax.set_title(stage_title, fontsize=11, fontweight="bold", color="#38BDF8", pad=8)
            ax.axis("off")

        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
        plt.savefig(storyboard_path, dpi=220, facecolor=fig.get_facecolor())
        plt.close(fig)

    return gif_path, storyboard_path
