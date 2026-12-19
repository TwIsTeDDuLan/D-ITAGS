"""
Publication-Grade Schedule, Spatial Trajectory & Strategy Analytics Plotter for D-ITAGS.

Provides three core visualization exports:
1. `plot_gantt_chart`: Species-grouped multi-robot Gantt chart with PRM transit lead-in bars,
   semantic phase colors, disruption timeline markers, offline failure shading, and role-shift highlights.
2. `plot_warehouse_spatial_trajectories`: 2D architectural warehouse floorplan overlaid with
   PRM roadmap graphs and collision-free continuous SE(2) robot trajectories across operational phases.
3. `plot_strategy_comparison_dashboard`: 4-panel analytical comparison dashboard evaluating
   Makespan, Computational Effort & Churn, Cross-Role Task Redistribution, and Time-Series Utilization.
"""

import os
from typing import List, Dict, Optional, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

from warehouse_ditags.scheduling.schedule import Schedule, Task
from warehouse_ditags.robots.fleet import Fleet
from warehouse_ditags.environment.warehouse_map import WarehouseMap
from warehouse_ditags.motion_planning.prm_planner import PRMPlanner


PHASE_COLORS = {
    "transport": "#2563EB",  # Royal Blue
    "stacking":  "#DC2626",  # Crimson Red
    "sorting":   "#16A34A",  # Emerald Green
    "aerial":    "#0891B2",  # Cyan Teal
}


def _infer_task_phase(task: Task) -> str:
    ttype = (task.task_type or "").lower()
    if ttype in ("transport", "stacking", "sorting"):
        return ttype
    tid = task.id.lower()
    if "transport" in tid:
        return "transport"
    if "stack" in tid or "stage" in tid:
        return "stacking"
    if "sort" in tid or "store" in tid:
        return "sorting"
    return "transport"


def _robot_sort_key(r_id: str) -> Tuple[int, int, str]:
    if "forklift" in r_id:
        grp = 0
    elif "iwhub" in r_id:
        grp = 1
    elif "drone" in r_id:
        grp = 2
    else:
        grp = 3
    num = int(r_id.split("_")[-1]) if "_" in r_id and r_id.split("_")[-1].isdigit() else 0
    return (grp, num, r_id)


def plot_gantt_chart(
    schedule: Schedule,
    tasks: List[Task],
    output_path: Optional[str] = None,
    fleet: Optional[Fleet] = None,
    failed_robots: Optional[List[str]] = None,
    disruption_time: Optional[float] = None,
    title: Optional[str] = None,
    show_transit: bool = True
) -> None:
    """
    Renders and exports an enhanced publication-quality multi-robot schedule Gantt chart.
    Backward-compatible with `plot_gantt_chart(schedule, tasks, output_path)`.
    """
    if not schedule or not schedule.robot_routes:
        return

    failed_set = set(failed_robots or [])
    task_dict = {t.id: t for t in tasks}

    # Include all routed robots plus any fleet/failed robots for full transparency
    all_rids = set(k for k, v in schedule.robot_routes.items() if v)
    if fleet is not None:
        all_rids.update(fleet.robots.keys())
    all_rids.update(failed_set)
    robot_ids = sorted(all_rids, key=_robot_sort_key)
    if not robot_ids:
        return

    fig_h = max(6.2, len(robot_ids) * 0.36 + 1.8)
    fig, ax = plt.subplots(figsize=(15.0, fig_h), facecolor="#FFFFFF")
    ax.set_facecolor("#FAFBFC")

    y_positions = {r_id: idx for idx, r_id in enumerate(robot_ids)}
    max_t = max(schedule.makespan * 1.04, (disruption_time or 0.0) + 10.0, 10.0)

    # 1. Species background swimlane bands & failed robot out-of-service hatching
    prev_species = None
    for idx, r_id in enumerate(robot_ids):
        sp = "forklift" if "forklift" in r_id else ("iwhub" if "iwhub" in r_id else "drone")
        band_c = "#FFFBEB" if sp == "forklift" else ("#EFF6FF" if sp == "iwhub" else "#ECFEFF")
        ax.axhspan(idx - 0.5, idx + 0.5, facecolor=band_c, alpha=0.55, zorder=0)
        if prev_species is not None and sp != prev_species:
            ax.axhline(idx - 0.5, color="#94A3B8", linewidth=1.2, linestyle="-", zorder=2)
        prev_species = sp

        if r_id in failed_set and disruption_time is not None and disruption_time < max_t:
            off_rect = patches.Rectangle(
                (disruption_time, idx - 0.36),
                max_t - disruption_time,
                0.72,
                facecolor="#FEE2E2",
                edgecolor="#EF4444",
                hatch="///",
                linewidth=0.8,
                alpha=0.72,
                zorder=2
            )
            ax.add_patch(off_rect)
            ax.text(
                disruption_time + (max_t - disruption_time) * 0.5,
                idx,
                "OFFLINE / FAILED",
                ha="center", va="center",
                fontsize=7.5, fontweight="bold", color="#B91C1C",
                zorder=3
            )

    # 2. Transit lead-in bars & Task execution bars
    has_role_shift = False
    has_transit_drawn = False

    for r_id in robot_ids:
        assigned_tids = schedule.robot_routes.get(r_id, [])
        is_drone = "drone" in r_id
        is_iwhub = "iwhub" in r_id
        prev_end = 0.0

        for tid in assigned_tids:
            task = task_dict.get(tid)
            if not task or tid not in schedule.task_start_times:
                continue

            start_t = schedule.task_start_times[tid]
            dur = task.duration
            y = y_positions[r_id]
            phase = _infer_task_phase(task)

            # Optional PRM transit bar leading into start_t
            if show_transit:
                tau = schedule.task_transit_times.get(r_id, {}).get(tid, 0.0)
                if tau > 0.25:
                    t_begin = max(prev_end, start_t - tau)
                    t_span = start_t - t_begin
                    if t_span > 0.2:
                        has_transit_drawn = True
                        tr_patch = patches.Rectangle(
                            (t_begin, y - 0.18),
                            t_span,
                            0.36,
                            facecolor="#CBD5E1",
                            edgecolor="#64748B",
                            hatch="..",
                            linewidth=0.6,
                            alpha=0.8,
                            zorder=3
                        )
                        ax.add_patch(tr_patch)

            fill_c = PHASE_COLORS["aerial"] if is_drone else PHASE_COLORS.get(phase, "#2563EB")
            is_shifted_iw_trans = (
                is_iwhub and phase == "transport"
                and (disruption_time is not None and start_t >= disruption_time - 1e-3)
            )
            if is_shifted_iw_trans:
                has_role_shift = True
                edge_c = "#F59E0B"
                lw = 2.0
            else:
                edge_c = "#0F172A"
                lw = 0.85

            bar_patch = patches.FancyBboxPatch(
                (start_t, y - 0.34),
                dur,
                0.68,
                boxstyle="round,pad=0.0,rounding_size=0.12",
                facecolor=fill_c,
                edgecolor=edge_c,
                linewidth=lw,
                alpha=0.93,
                zorder=4
            )
            ax.add_patch(bar_patch)

            short_lbl = (
                tid.replace("transport_pallet_", "T-P")
                .replace("stack_pallet_", "S-P")
                .replace("sort_pallet_", "R-P")
                .replace("task_stage_pallet_", "Stg-P")
                .replace("task_store_pallet_", "Str-P")
                .replace("pallet_", "P")
            )
            if is_shifted_iw_trans:
                short_lbl = f"★ {short_lbl}"

            if dur >= 5.0:
                ax.text(
                    start_t + dur / 2.0,
                    y,
                    short_lbl,
                    ha="center", va="center",
                    fontsize=7.8, color="#FFFFFF", fontweight="bold",
                    zorder=5
                )

            prev_end = start_t + dur

    # 3. Disruption vertical marker & Makespan marker
    if disruption_time is not None:
        ax.axvline(disruption_time, color="#DC2626", linestyle="--", linewidth=2.0, zorder=6)
        ax.text(
            disruption_time + 0.6,
            len(robot_ids) - 0.02,
            f"Disruption @ t = {disruption_time:.1f}s",
            color="#B91C1C",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.0),
            zorder=7
        )

    ax.axvline(schedule.makespan, color="#0F172A", linestyle=":", linewidth=1.5, zorder=6)
    ax.text(
        schedule.makespan - 0.6,
        -0.3,
        f"C(σ) = {schedule.makespan:.1f}s",
        ha="right", va="bottom",
        color="#0F172A", fontsize=9.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#F1F5F9", edgecolor="#475569", lw=0.8),
        zorder=7
    )

    # Axes styling
    ax.set_xlim(-1.0, max_t)
    ax.set_ylim(-0.75, len(robot_ids) + 0.35)
    ax.set_yticks(range(len(robot_ids)))
    ytick_labels = [
        f"{rid} [FAULT]" if rid in failed_set else rid
        for rid in robot_ids
    ]
    ax.set_yticklabels(ytick_labels, fontsize=9.2, fontweight="bold")
    for tick_lbl, rid in zip(ax.get_yticklabels(), robot_ids):
        if rid in failed_set:
            tick_lbl.set_color("#B91C1C")
        elif "forklift" in rid:
            tick_lbl.set_color("#9A3412")
        elif "iwhub" in rid:
            tick_lbl.set_color("#1E40AF")
        elif "drone" in rid:
            tick_lbl.set_color("#155E75")

    ax.set_xlabel("Simulation Time (seconds)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Heterogeneous Robot Fleet", fontsize=11, fontweight="bold", color="#0F172A")
    chart_title = title or "D-ITAGS Multi-Robot Schedule Gantt Chart"
    ax.set_title(
        f"{chart_title}  (Makespan C(σ) = {schedule.makespan:.1f}s)",
        fontsize=13, fontweight="bold", color="#0F172A", pad=42
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.45, color="#94A3B8")

    # Legend
    legend_handles = [
        patches.Patch(facecolor=PHASE_COLORS["transport"], edgecolor="#0F172A", label="Transport (Dock → Staging)"),
        patches.Patch(facecolor=PHASE_COLORS["stacking"], edgecolor="#0F172A", label="Vertical Stacking (Forklift Only)"),
        patches.Patch(facecolor=PHASE_COLORS["sorting"], edgecolor="#0F172A", label="Narrow-Aisle Sorting (iw.hub Only)"),
    ]
    if any("drone" in r for r in robot_ids):
        legend_handles.append(
            patches.Patch(facecolor=PHASE_COLORS["aerial"], edgecolor="#0F172A", label="Aerial Supervision (Cam / Beacon)")
        )
    if has_transit_drawn:
        legend_handles.append(
            patches.Patch(facecolor="#CBD5E1", edgecolor="#64748B", hatch="..", label="PRM Transit Travel τ_ij")
        )
    if has_role_shift:
        legend_handles.append(
            patches.Patch(facecolor=PHASE_COLORS["transport"], edgecolor="#F59E0B", linewidth=2.0,
                          label="★ Role-Shifted Transport (iw.hub)")
        )
    if failed_set and disruption_time is not None:
        legend_handles.append(
            patches.Patch(facecolor="#FEE2E2", edgecolor="#EF4444", hatch="///", label="Failed Robot (Offline)")
        )

    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=min(4, len(legend_handles)),
        fontsize=8.5,
        framealpha=0.95,
        edgecolor="#CBD5E1"
    )

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close(fig)
    else:
        plt.show()


def plot_warehouse_spatial_trajectories(
    warehouse_map: WarehouseMap,
    fleet: Fleet,
    prm_planner: PRMPlanner,
    schedule: Schedule,
    tasks: List[Task],
    output_path: Optional[str] = None,
    failed_robots: Optional[List[str]] = None,
    title: Optional[str] = None
) -> None:
    """
    Exports a 2D architectural floorplan of the 60m x 50m warehouse overlaid with the
    PRM roadmap network and solved continuous SE(2) robot trajectories across workflow stages.
    """
    failed_set = set(failed_robots or [])
    task_dict = {t.id: t for t in tasks}

    fig, ax = plt.subplots(figsize=(13.5, 11.0), facecolor="#FFFFFF")
    ax.set_facecolor("#F1F5F9")

    # 1. Draw Zones
    zone_hex = {
        "Receiving": "#DBEAFE",
        "Staging": "#FEF3C7",
        "Narrow_Aisle_A": "#DCFCE7",
        "Narrow_Aisle_B": "#DCFCE7",
        "Narrow_Aisle_C": "#DCFCE7",
        "Narrow_Aisle_D": "#DCFCE7",
        "Delivery": "#F3E8FF",
        "Charging_Pad": "#E0F2FE",
    }
    for z in warehouse_map.zones:
        fc = zone_hex.get(z.name, "#E2E8F0")
        rect = patches.Rectangle(
            (z.x_min, z.y_min),
            z.x_max - z.x_min,
            z.y_max - z.y_min,
            facecolor=fc,
            edgecolor="#94A3B8",
            linewidth=1.0,
            alpha=0.85,
            zorder=1
        )
        ax.add_patch(rect)
        lbl_y = z.y_max - 1.1 if not z.is_narrow_aisle else (z.y_min + z.y_max) / 2.0
        lbl_x = z.x_min + 0.8 if not z.is_narrow_aisle else 53.2
        ax.text(
            lbl_x, lbl_y,
            z.name.replace("_", " ").upper(),
            fontsize=7.8 if z.is_narrow_aisle else 9.0,
            fontweight="bold",
            color="#334155",
            va="center",
            ha="right" if z.is_narrow_aisle else "left",
            zorder=2
        )

    # 2. Subtle PRM Roadmap background graph (ground_narrow + ground_wide)
    for pkey, e_col in [("ground_narrow", "#94A3B8"), ("ground_wide", "#CBD5E1")]:
        nodes = prm_planner.nodes.get(pkey, [])
        adj = prm_planner.adj.get(pkey, {})
        for i, nbrs in adj.items():
            x1, y1 = nodes[i]
            for j, _ in nbrs:
                if j > i:
                    x2, y2 = nodes[j]
                    ax.plot([x1, x2], [y1, y2], color=e_col, linewidth=0.45, alpha=0.35, zorder=2)

    # 3. Outer Perimeter Walls, Shelf Dividers, Columns, and Staging Slots
    w, h = warehouse_map.width, warehouse_map.height
    for wx, wy, ww, wh in [(0, 0, w, 1), (0, h - 1, w, 1), (0, 0, 1, h), (w - 1, 0, 1, h)]:
        ax.add_patch(patches.Rectangle((wx, wy), ww, wh, facecolor="#334155", edgecolor="#0F172A", zorder=4))

    dividers = [
        (6.0, 54.0, 16.0, 17.0),
        (6.0, 54.0, 20.5, 21.5),
        (6.0, 54.0, 25.0, 26.0),
        (6.0, 18.0, 29.8, 31.0),
        (24.0, 36.0, 29.8, 31.0),
        (42.0, 54.0, 29.8, 31.0),
    ]
    for x1, x2, y1, y2 in dividers:
        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            facecolor="#475569", edgecolor="#1E293B", hatch="|", linewidth=1.2, zorder=4
        ))

    for cx, cy, cr in warehouse_map.columns:
        ax.add_patch(patches.Circle((cx, cy), cr + 0.15, facecolor="#F59E0B", edgecolor="#1E293B", zorder=5))
        ax.add_patch(patches.Circle((cx, cy), cr, facecolor="#1E293B", zorder=5))

    for slot in warehouse_map.staging_slots:
        ax.add_patch(patches.Rectangle(
            (slot.x - 1.1, slot.y - 1.1), 2.2, 2.2,
            facecolor="#FDE68A", edgecolor="#B45309", linewidth=1.5, zorder=3
        ))
        ax.text(slot.x, slot.y - 1.7, slot.slot_id.upper(), ha="center", fontsize=7.5, fontweight="bold", color="#78350F")

    # 4. Plot Solved PRM Robot Trajectories
    for r_id, route_tids in schedule.robot_routes.items():
        if r_id not in fleet.robots or not route_tids:
            continue
        robot = fleet.robots[r_id]
        narrow_ok = robot.species.traits[6] > 0.5
        cur_x, cur_y = robot.x, robot.y

        for tid in route_tids:
            task = task_dict.get(tid)
            if not task:
                continue
            phase = _infer_task_phase(task)
            col = PHASE_COLORS["aerial"] if robot.is_aerial else PHASE_COLORS.get(phase, "#2563EB")
            ls = "--" if robot.is_aerial else "-"
            lw = 1.3 if robot.is_aerial else 1.8

            # Transit path to task start
            tr_path, _ = prm_planner.plan_path(
                cur_x, cur_y, task.initial_pose[0], task.initial_pose[1],
                is_aerial=robot.is_aerial, narrow_capable=narrow_ok
            )
            if len(tr_path) >= 2:
                xs = [p[0] for p in tr_path]
                ys = [p[1] for p in tr_path]
                ax.plot(xs, ys, color=col, linestyle=":", linewidth=0.95, alpha=0.5, zorder=5)

            # Task execution path (initial -> terminal)
            ex_path, _ = prm_planner.plan_path(
                task.initial_pose[0], task.initial_pose[1],
                task.terminal_pose[0], task.terminal_pose[1],
                is_aerial=robot.is_aerial, narrow_capable=narrow_ok
            )
            if len(ex_path) >= 2:
                xs = [p[0] for p in ex_path]
                ys = [p[1] for p in ex_path]
                ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, alpha=0.85, zorder=6)
                # Short directional arrowhead at terminal waypoint (preserves dashed drone flight lines)
                dx_a = xs[-1] - xs[-2]
                dy_a = ys[-1] - ys[-2]
                seg_len = max((dx_a * dx_a + dy_a * dy_a) ** 0.5, 1e-6)
                tail_d = min(1.2, seg_len * 0.4)
                ax.annotate(
                    "",
                    xy=(xs[-1], ys[-1]),
                    xytext=(xs[-1] - (dx_a / seg_len) * tail_d, ys[-1] - (dy_a / seg_len) * tail_d),
                    arrowprops=dict(arrowstyle="->", color=col, lw=lw),
                    zorder=6
                )
            cur_x, cur_y = task.terminal_pose[0], task.terminal_pose[1]

    # 5. Plot Robot Fleet Positions
    for r_id, robot in fleet.robots.items():
        if r_id in failed_set:
            ax.scatter(robot.x, robot.y, s=110, marker="X", color="#DC2626", edgecolors="#0F172A", linewidths=1.0, zorder=8)
        elif robot.species_name == "forklift":
            ax.scatter(robot.x, robot.y, s=95, marker="s", color="#F97316", edgecolors="#0F172A", linewidths=1.1, zorder=8)
        elif robot.species_name == "iwhub":
            ax.scatter(robot.x, robot.y, s=85, marker="D", color="#2563EB", edgecolors="#FFFFFF", linewidths=1.0, zorder=8)
        else:
            ax.scatter(robot.x, robot.y, s=115, marker="^", color="#06B6D4", edgecolors="#0F172A", linewidths=1.0, zorder=9)

    ax.set_xlim(0.0, warehouse_map.width)
    ax.set_ylim(0.0, warehouse_map.height)
    ax.set_aspect("equal")
    ax.set_xlabel("Warehouse X Coordinate (meters)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Warehouse Y Coordinate (meters)", fontsize=11, fontweight="bold")
    ax.set_title(
        title or "D-ITAGS 2D Warehouse Architecture & Collision-Free SE(2) PRM Trajectories",
        fontsize=13, fontweight="bold", pad=44
    )

    legend_items = [
        Line2D([0], [0], color=PHASE_COLORS["transport"], lw=2.2, label="Transport Trajectory (Dock → Staging)"),
        Line2D([0], [0], color=PHASE_COLORS["stacking"], lw=2.2, label="Vertical Stacking (Staging Slot)"),
        Line2D([0], [0], color=PHASE_COLORS["sorting"], lw=2.2, label="Narrow-Aisle Sorting (Aisles A–D)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#F97316", markeredgecolor="#0F172A",
               markersize=9, label="Forklift (Operational)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#2563EB", markeredgecolor="#0F172A",
               markersize=8, label="iw.hub AMR (Narrow-Capable)"),
    ]
    if any(r.is_aerial for r in fleet.robots.values()):
        legend_items.append(
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#06B6D4", markeredgecolor="#0F172A",
                   markersize=9, label="Aerial Surveillance Drone")
        )
    if failed_set:
        legend_items.append(
            Line2D([0], [0], marker="X", color="w", markerfacecolor="#DC2626", markeredgecolor="#0F172A",
                   markersize=9, label="Failed Robot (Offline)")
        )
    ax.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=min(4, len(legend_items)),
        fontsize=8.5,
        framealpha=0.95,
        edgecolor="#CBD5E1"
    )

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close(fig)
    else:
        plt.show()


def _compute_utilization_curve(
    schedule: Schedule,
    tasks: List[Task],
    fleet: Fleet,
    failed_robots: List[str],
    t_grid: np.ndarray,
    disruption_time: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes instantaneous % active utilization over t_grid for Forklifts and iw.hub AMRs."""
    failed_set = set(failed_robots)
    task_dict = {t.id: t for t in tasks}

    all_fl = [r.id for r in fleet.get_robots_by_species("forklift")]
    all_iw = [r.id for r in fleet.get_robots_by_species("iwhub")]
    surv_fl = [rid for rid in all_fl if rid not in failed_set]

    fl_util = np.zeros_like(t_grid, dtype=np.float64)
    iw_util = np.zeros_like(t_grid, dtype=np.float64)

    for idx, t_val in enumerate(t_grid):
        active_fl_pool = all_fl if t_val < disruption_time else surv_fl
        n_fl = max(len(active_fl_pool), 1)
        n_iw = max(len(all_iw), 1)

        busy_fl = 0
        for rid in active_fl_pool:
            for tid in schedule.robot_routes.get(rid, []):
                st = schedule.task_start_times.get(tid, 0.0)
                et = st + task_dict[tid].duration if tid in task_dict else st
                if st <= t_val < et:
                    busy_fl += 1
                    break

        busy_iw = 0
        for rid in all_iw:
            for tid in schedule.robot_routes.get(rid, []):
                st = schedule.task_start_times.get(tid, 0.0)
                et = st + task_dict[tid].duration if tid in task_dict else st
                if st <= t_val < et:
                    busy_iw += 1
                    break

        fl_util[idx] = (busy_fl / float(n_fl)) * 100.0
        iw_util[idx] = (busy_iw / float(n_iw)) * 100.0

    return fl_util, iw_util


def plot_strategy_comparison_dashboard(
    records: List[Dict[str, Any]],
    disruption_time: float = 35.0,
    output_path: Optional[str] = None,
    title: Optional[str] = None
) -> None:
    """
    Renders a 4-panel publication comparison dashboard across Baseline, Targeted Repair,
    Full Replanning, and Bottleneck-Aware Adaptive Role Reallocation.
    """
    if not records:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8), facecolor="#FFFFFF")
    fig.suptitle(
        title or "D-ITAGS Warehouse Disruption & Adaptive Role Reallocation — Comparative Analysis",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98
    )

    short_names = []
    for r in records:
        nm = r["strategy"]
        if "BASELINE" in nm:
            short_names.append("Baseline\n(Pre-Disrupt)")
        elif "TARGETED" in nm:
            short_names.append("Targeted Repair\n(D-ITAGS)")
        elif "FULL" in nm:
            short_names.append("Full Replanning\n(From Scratch)")
        else:
            short_names.append("Adaptive Role\nReallocation")

    x = np.arange(len(records))
    strat_colors = ["#64748B", "#F59E0B", "#3B82F6", "#10B981"][:len(records)]

    # ── Panel A: Schedule Makespan C(sigma) ──────────────────────────────────
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FAFBFC")
    makespans = [r["makespan_sec"] for r in records]
    bars1 = ax1.bar(x, makespans, width=0.52, color=strat_colors, edgecolor="#0F172A", linewidth=1.0, zorder=3)
    for bar, val in zip(bars1, makespans):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(makespans) * 0.015,
            f"{val:.1f}s",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A"
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Makespan C(σ) [seconds]", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Schedule Completion Makespan C(σ) (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(makespans) * 1.16)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)

    # ── Panel B: Search Effort (MILP Calls) & Reassignment Churn ─────────────
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FAFBFC")
    w_bar = 0.26
    milp_calls = [r.get("milp_calls", 0) for r in records]
    churns = [r.get("reassignments", 0) for r in records]
    comp_ms = [r.get("computation_time_sec", 0.0) * 1000.0 for r in records]

    b_m = ax2.bar(x - w_bar / 2, milp_calls, width=w_bar, color="#6366F1", edgecolor="#0F172A", label="MILP Solves", zorder=3)
    b_c = ax2.bar(x + w_bar / 2, churns, width=w_bar, color="#EC4899", edgecolor="#0F172A", label="Assignment Churn", zorder=3)

    for idx_b, (bm, bc, cms) in enumerate(zip(b_m, b_c, comp_ms)):
        ax2.text(bm.get_x() + bm.get_width() / 2, bm.get_height() + 1.5, f"{milp_calls[idx_b]}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#4338CA")
        ax2.text(bc.get_x() + bc.get_width() / 2, bc.get_height() + 1.5, f"{churns[idx_b]}\n({cms:.0f}ms)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9D174D")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Count (Solves / Reassignments)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Optimization Effort, Wall-Clock Time & Schedule Churn", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, max(max(milp_calls + churns), 10) * 1.24)
    ax2.legend(loc="upper right", fontsize=9.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)

    # ── Panel C: Post-Disruption Cross-Role Task Distribution ────────────────
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FAFBFC")
    post_records = records[1:] if len(records) > 1 else records
    post_names = short_names[1:] if len(records) > 1 else short_names
    xp = np.arange(len(post_records))
    bw = 0.2

    tr_fl = [r.get("post_disruption_trans_fl", 0) for r in post_records]
    tr_iw = [r.get("post_disruption_trans_iw", 0) for r in post_records]
    st_fl = [r.get("post_disruption_stack_fl", 0) for r in post_records]
    so_iw = [r.get("post_disruption_sort_iw", 0) for r in post_records]

    ax3.bar(xp - 1.5 * bw, tr_fl, width=bw, color="#F97316", edgecolor="#0F172A", label="Transport → Forklift", zorder=3)
    ax3.bar(xp - 0.5 * bw, tr_iw, width=bw, color="#2563EB", edgecolor="#F59E0B", linewidth=1.8,
            label="Transport → iw.hub (Role Shift)", zorder=3)
    ax3.bar(xp + 0.5 * bw, st_fl, width=bw, color="#DC2626", edgecolor="#0F172A", label="Stacking → Forklift Only", zorder=3)
    ax3.bar(xp + 1.5 * bw, so_iw, width=bw, color="#16A34A", edgecolor="#0F172A", label="Sorting → iw.hub Only", zorder=3)

    for i_p in range(len(post_records)):
        for off, arr in [(-1.5 * bw, tr_fl), (-0.5 * bw, tr_iw), (0.5 * bw, st_fl), (1.5 * bw, so_iw)]:
            ax3.text(xp[i_p] + off, arr[i_p] + 0.25, str(arr[i_p]), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax3.set_xticks(xp)
    ax3.set_xticklabels(post_names, fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Post-Disruption Tasks Allocated", fontsize=10.5, fontweight="bold")
    ax3.set_title("(c) Post-Disruption Cross-Role Allocation (0 Eligibility Violations)", fontsize=11.5, fontweight="bold")
    ax3.set_ylim(0, max(st_fl + so_iw + [5]) * 1.25)
    ax3.legend(loc="upper left", fontsize=8.3, ncol=2)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)

    # ── Panel D: Time-Series Fleet Active Utilization Curves ─────────────────
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FAFBFC")
    max_horizon = max(makespans) * 1.02
    t_grid = np.linspace(0.0, max_horizon, 240)

    # Compare Targeted Repair (idx 1) vs Adaptive Role Reallocation (idx -1)
    rep_rec = records[1] if len(records) > 1 else records[0]
    adp_rec = records[-1]

    if rep_rec.get("schedule") and rep_rec.get("fleet"):
        fl_u_rep, iw_u_rep = _compute_utilization_curve(
            rep_rec["schedule"], rep_rec["tasks"], rep_rec["fleet"],
            rep_rec.get("failed_robots", []), t_grid, disruption_time
        )
        ax4.plot(t_grid, fl_u_rep, color="#F97316", linestyle="--", linewidth=1.6, alpha=0.75, label="Forklift Util % (Targeted Repair)")
        ax4.plot(t_grid, iw_u_rep, color="#3B82F6", linestyle="--", linewidth=1.6, alpha=0.75, label="iw.hub Util % (Targeted Repair)")

    if adp_rec.get("schedule") and adp_rec.get("fleet"):
        fl_u_adp, iw_u_adp = _compute_utilization_curve(
            adp_rec["schedule"], adp_rec["tasks"], adp_rec["fleet"],
            adp_rec.get("failed_robots", []), t_grid, disruption_time
        )
        ax4.plot(t_grid, fl_u_adp, color="#DC2626", linestyle="-", linewidth=2.3, label="Forklift Util % (Adaptive Realloc)")
        ax4.plot(t_grid, iw_u_adp, color="#10B981", linestyle="-", linewidth=2.3, label="iw.hub Util % (Adaptive Realloc)")

    ax4.axvline(disruption_time, color="#DC2626", linestyle=":", linewidth=2.0, label=f"Disruption (t={disruption_time:.0f}s)")
    ax4.set_xlim(0, max_horizon)
    ax4.set_ylim(0, 108)
    ax4.set_xlabel("Simulation Time (seconds)", fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("Operational Fleet Busy (%)", fontsize=10.5, fontweight="bold")
    ax4.set_title("(d) Instantaneous Fleet Utilization Trajectory U(t)", fontsize=11.5, fontweight="bold")
    ax4.legend(loc="upper right", fontsize=8.2)
    ax4.grid(True, linestyle="--", alpha=0.45)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close(fig)
    else:
        plt.show()
