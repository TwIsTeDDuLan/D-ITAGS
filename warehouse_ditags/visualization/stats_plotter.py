"""
Schedule Performance & Gantt Chart Visualization Module for D-ITAGS.

Exports publication-quality Matplotlib Gantt charts depicting:
- Multi-robot timeline assignments.
- Task durations, start/finish bounds, and makespan C(sigma).
- Robot route execution sequences.
"""

import os
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from warehouse_ditags.scheduling.schedule import Schedule, Task


def plot_gantt_chart(
    schedule: Schedule,
    tasks: List[Task],
    output_path: Optional[str] = None
) -> None:
    """
    Renders and exports a multi-robot schedule Gantt chart.

    Args:
        schedule: Solved Schedule instance containing task start times and robot routes.
        tasks: List of Task instances with task durations.
        output_path: Optional file path (e.g. 'experiments/results/gantt_chart.png') to save PNG.
            If None, calls plt.show() interactively.
    """
    if not schedule or not schedule.robot_routes:
        return

    task_dict = {t.id: t for t in tasks}
    robot_ids = sorted(schedule.robot_routes.keys())
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.tab20.colors
    y_positions = {r_id: idx for idx, r_id in enumerate(robot_ids)}

    for idx, (t_id, start_t) in enumerate(schedule.task_start_times.items()):
        task = task_dict.get(t_id)
        if not task:
            continue
        duration = task.duration
        c = colors[idx % len(colors)]

        # Find which robot is assigned to this task
        for r_id, assigned_tasks in schedule.robot_routes.items():
            if t_id in assigned_tasks:
                y = y_positions[r_id]
                ax.broken_barh([(start_t, duration)], (y - 0.35, 0.7), facecolors=c, edgecolor='black')
                ax.text(start_t + duration / 2, y, t_id, ha='center', va='center', fontsize=8, color='black', weight='bold')

    ax.set_yticks(range(len(robot_ids)))
    ax.set_yticklabels(robot_ids, fontsize=10, weight='bold')
    ax.set_xlabel("Time (seconds)", fontsize=11, weight='bold')
    ax.set_ylabel("Robot ID", fontsize=11, weight='bold')
    ax.set_title(f"D-ITAGS Multi-Robot Schedule Gantt Chart (Makespan: {schedule.makespan:.1f}s)", fontsize=13, weight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
    else:
        plt.show()
