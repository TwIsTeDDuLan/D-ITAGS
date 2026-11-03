"""
Pygame 2D Real-Time Visualizer & Interactive HUD Dashboard for D-ITAGS.

Renders:
- Floor layout: Receiving bay, staging buffer slots, narrow aisles A-D, columns, and charging pads.
- Robot agents: Drones with alpha-blended FOV camera cones and battery bars, Forklifts with prongs, and iw.hub AMRs.
- Planned trajectories and waypoints.
- Color-coded cargo pallets with heavy badge identifiers.
- Live telemetry HUD displaying D-ITAGS metrics: Makespan C(sigma), APR, NSQ, TETAQ, and event ticker.
- Interactive keyboard injection triggers: [D] Delay, [H] Heavy Pallet, [F] Drone Failure, [N] New Agent.
"""

import math
import sys
from typing import Optional, Tuple
import pygame
from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.robots.robot import RobotState


class WarehouseRenderer:
    """
    Real-time 2D graphical display for continuous multi-robot warehouse execution.

    Attributes:
        sim (WarehouseSimulator): Simulator instance being visualized.
        screen_width (int): Window width in pixels (1200).
        screen_height (int): Window height in pixels (1000).
        hud_height (int): Bottom telemetry panel height in pixels (140).
        map_view_height (int): Warehouse floor viewing area height (860).
        scale_x (float): Screen pixels per world meter along X.
        scale_y (float): Screen pixels per world meter along Y.
    """

    def __init__(
        self,
        simulator: WarehouseSimulator,
        screen_width: int = 1200,
        screen_height: int = 1000
    ):
        """
        Initializes Pygame display, fonts, and coordinate scalers.

        Args:
            simulator: Active WarehouseSimulator instance.
            screen_width: Width in pixels (default 1200).
            screen_height: Height in pixels (default 1000).
        """
        self.sim = simulator
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.hud_height = 140
        self.map_view_height = screen_height - self.hud_height

        self.scale_x = screen_width / simulator.warehouse_map.width
        self.scale_y = self.map_view_height / simulator.warehouse_map.height

        pygame.init()
        pygame.display.set_caption("D-ITAGS: Multi-Robot Warehouse Simulation & Targeted Repair")
        self.screen = pygame.display.set_mode((screen_width, screen_height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 16)
        self.font_bold = pygame.font.SysFont("Arial", 18, bold=True)
        self.title_font = pygame.font.SysFont("Arial", 22, bold=True)

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """
        Converts SE(2) continuous coordinates (origin bottom-left) to screen pixel coordinates (origin top-left).

        Args:
            x: Continuous world x-coordinate in meters.
            y: Continuous world y-coordinate in meters.

        Returns:
            Tuple[int, int]: (screen_x, screen_y) pixel position.
        """
        sx = int(x * self.scale_x)
        sy = int((self.sim.warehouse_map.height - y) * self.scale_y)
        return sx, sy

    def render(self) -> None:
        """Draws current warehouse state, obstacles, robots, pallets, and HUD overlay."""
        self.screen.fill((248, 249, 250))  # Off-white background

        # 1. Draw Zones
        for z in self.sim.warehouse_map.zones:
            x1, y1 = self.world_to_screen(z.x_min, z.y_max)
            x2, y2 = self.world_to_screen(z.x_max, z.y_min)
            rect = pygame.Rect(x1, y1, x2 - x1, y2 - y1)
            pygame.draw.rect(self.screen, z.color_rgb, rect)
            pygame.draw.rect(self.screen, (180, 180, 180), rect, 1)

            # Zone label
            lbl = self.font.render(z.name.replace("_", " "), True, (80, 80, 80))
            self.screen.blit(lbl, (x1 + 6, y1 + 6))

        # 2. Draw Aisle Walls & Obstacles
        wall_color = (70, 70, 80)
        # Structural columns
        for cx, cy, cr in self.sim.warehouse_map.columns:
            scx, scy = self.world_to_screen(cx, cy)
            s_radius = max(2, int(cr * self.scale_x))
            pygame.draw.circle(self.screen, wall_color, (scx, scy), s_radius)

        # Shelf dividers
        dividers = [
            (6.0, 54.0, 16.0, 17.0),
            (6.0, 54.0, 20.5, 21.5),
            (6.0, 54.0, 25.0, 26.0),
            (6.0, 18.0, 29.8, 31.0),
            (24.0, 36.0, 29.8, 31.0),
            (42.0, 54.0, 29.8, 31.0)
        ]
        for x1, x2, y1, y2 in dividers:
            sx1, sy1 = self.world_to_screen(x1, y2)
            sx2, sy2 = self.world_to_screen(x2, y1)
            pygame.draw.rect(self.screen, wall_color, pygame.Rect(sx1, sy1, sx2 - sx1, sy2 - sy1))

        # 3. Draw Staging Slots
        for slot in self.sim.warehouse_map.staging_slots:
            sx, sy = self.world_to_screen(slot.x, slot.y)
            pygame.draw.rect(self.screen, (140, 140, 140), pygame.Rect(sx - 15, sy - 15, 30, 30), 2)
            slot_lbl = self.font.render(f"{slot.slot_id} ({slot.count}/5)", True, (100, 100, 100))
            self.screen.blit(slot_lbl, (sx - 20, sy + 18))

        # 4. Draw Pallets
        for pallet in self.sim.pallets:
            px, py = self.world_to_screen(pallet.current_x, pallet.current_y)
            p_color = pallet.color.rgb
            p_size = 14 if not pallet.is_heavy() else 18
            pygame.draw.rect(self.screen, p_color, pygame.Rect(px - p_size // 2, py - p_size // 2, p_size, p_size))
            pygame.draw.rect(self.screen, (0, 0, 0), pygame.Rect(px - p_size // 2, py - p_size // 2, p_size, p_size), 1)

            # Heavy badge if 150kg
            if pallet.is_heavy():
                h_lbl = self.font.render("H", True, (255, 255, 255))
                self.screen.blit(h_lbl, (px - 4, py - 8))

        # 5. Draw Robot Motion Paths & Robots
        for r_id, robot in self.sim.fleet.robots.items():
            rx, ry = self.world_to_screen(robot.x, robot.y)

            # Draw planned path waypoints
            if robot.current_path and robot.path_index < len(robot.current_path):
                pts = [self.world_to_screen(p[0], p[1]) for p in robot.current_path[robot.path_index:]]
                if len(pts) > 1:
                    pygame.draw.lines(self.screen, (120, 150, 200), False, pts, 2)

            if robot.is_aerial:
                # Drone visualization (Cyan Quadcopter with FOV Camera Cone)
                fov_radius = int(5.0 * self.scale_x)
                fov_surface = pygame.Surface((fov_radius * 2, fov_radius * 2), pygame.SRCALPHA)
                pygame.draw.circle(fov_surface, (0, 200, 255, 45), (fov_radius, fov_radius), fov_radius)
                self.screen.blit(fov_surface, (rx - fov_radius, ry - fov_radius))

                # Quadcopter cross
                d_color = (0, 160, 220)
                pygame.draw.line(self.screen, d_color, (rx - 10, ry - 10), (rx + 10, ry + 10), 3)
                pygame.draw.line(self.screen, d_color, (rx - 10, ry + 10), (rx + 10, ry - 10), 3)
                pygame.draw.circle(self.screen, (20, 20, 20), (rx, ry), 5)

                # Battery bar
                if robot.drone_battery:
                    pct = robot.drone_battery.battery_percentage
                    bar_w = 24
                    bar_color = (40, 180, 40) if pct > 35 else (220, 40, 40)
                    pygame.draw.rect(self.screen, (100, 100, 100), pygame.Rect(rx - 12, ry - 18, bar_w, 4))
                    pygame.draw.rect(self.screen, bar_color, pygame.Rect(rx - 12, ry - 18, int(bar_w * (pct / 100.0)), 4))

            elif robot.species_name == "forklift":
                # Forklift (Orange vehicle with front tines)
                f_color = (240, 120, 20)
                f_rect = pygame.Rect(rx - 10, ry - 8, 20, 16)
                pygame.draw.rect(self.screen, f_color, f_rect)
                pygame.draw.rect(self.screen, (0, 0, 0), f_rect, 1)
                pygame.draw.line(self.screen, (50, 50, 50), (rx + 10, ry - 5), (rx + 16, ry - 5), 2)
                pygame.draw.line(self.screen, (50, 50, 50), (rx + 10, ry + 5), (rx + 16, ry + 5), 2)

            else:
                # iw.hub AMR (Navy / Blue compact rectangle)
                i_color = (30, 80, 180)
                i_rect = pygame.Rect(rx - 8, ry - 8, 16, 16)
                pygame.draw.rect(self.screen, i_color, i_rect)
                pygame.draw.rect(self.screen, (255, 255, 255), i_rect, 1)

            # Robot label
            r_lbl = self.font.render(robot.id, True, (20, 20, 20))
            self.screen.blit(r_lbl, (rx - 16, ry + 10))

        # 6. Draw HUD Dashboard (Bottom Panel)
        hud_rect = pygame.Rect(0, self.map_view_height, self.screen_width, self.hud_height)
        pygame.draw.rect(self.screen, (28, 32, 40), hud_rect)
        pygame.draw.line(self.screen, (60, 70, 85), (0, self.map_view_height), (self.screen_width, self.map_view_height), 2)

        # D-ITAGS metrics
        node = self.sim.current_allocation_node
        apr_val = node.apr if node else 0.0
        nsq_val = node.nsq if node else 0.0
        tetaq_val = node.tetaq if node else 0.0
        ms_val = node.schedule.makespan if (node and node.schedule) else 0.0

        title_lbl = self.title_font.render("D-ITAGS Dynamic Multi-Robot Task Allocation & Motion Planning", True, (255, 255, 255))
        self.screen.blit(title_lbl, (20, self.map_view_height + 12))

        m1 = self.font_bold.render(f"Sim Time: {self.sim.sim_time:.1f}s", True, (0, 210, 255))
        m2 = self.font_bold.render(f"Makespan C(σ): {ms_val:.1f}s", True, (255, 200, 60))
        m3 = self.font_bold.render(f"APR: {apr_val:.3f}", True, (120, 255, 120) if apr_val < 0.05 else (255, 120, 120))
        m4 = self.font_bold.render(f"NSQ: {nsq_val:.3f}", True, (200, 200, 255))
        m5 = self.font_bold.render(f"TETAQ: {tetaq_val:.3f}", True, (255, 150, 255))
        m6 = self.font.render(f"Tasks Completed: {self.sim.completed_tasks_count} / {len(self.sim.tasks)}", True, (220, 220, 220))
        m7 = self.font.render(f"Targeted Repairs: {self.sim.repair_count}", True, (255, 180, 100))

        self.screen.blit(m1, (20, self.map_view_height + 45))
        self.screen.blit(m2, (180, self.map_view_height + 45))
        self.screen.blit(m3, (360, self.map_view_height + 45))
        self.screen.blit(m4, (480, self.map_view_height + 45))
        self.screen.blit(m5, (600, self.map_view_height + 45))
        self.screen.blit(m6, (740, self.map_view_height + 45))
        self.screen.blit(m7, (940, self.map_view_height + 45))

        # Recent events ticker
        latest_event_str = "Status: Nominal execution."
        if self.sim.recent_events:
            ev = self.sim.recent_events[-1]
            latest_event_str = f"LATEST REPAIR EVENT: [{ev.event_type.value.upper()}] at {ev.timestamp:.1f}s - {ev.details}"

        ev_lbl = self.font_bold.render(latest_event_str, True, (255, 100, 100) if "EVENT" in latest_event_str else (160, 220, 160))
        self.screen.blit(ev_lbl, (20, self.map_view_height + 75))

        # Instructions / Keyboard Shortcuts
        keys_lbl = self.font.render("Shortcuts: [Space] Pause | [D] Delay | [H] Heavy Pallet | [F] Fail Drone | [N] New Agent | [Esc] Quit", True, (160, 170, 185))
        self.screen.blit(keys_lbl, (20, self.map_view_height + 105))

        pygame.display.flip()

    def handle_events(self) -> bool:
        """
        Processes Pygame keyboard inputs for dynamic disruption injection.

        Keys:
        - `Esc`: Request application exit.
        - `D`: Inject TASK_DELAY disruption.
        - `H`: Inject INCREASED_TRAITS disruption (heavy pallet 700kg).
        - `F`: Inject AGENT_FAILURE disruption (drone failure).
        - `N`: Inject NEW_AGENT disruption (spawn new iw.hub).

        Returns:
            bool: False if quit requested, True to continue running.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_d:
                    if self.sim.tasks:
                        from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
                        ev = RepairEvent(
                            event_type=EventType.TASK_DELAY,
                            timestamp=self.sim.sim_time,
                            task_id=self.sim.tasks[0].id,
                            details={"delay_seconds": 10.0}
                        )
                        self.sim.recent_events.append(ev)
                        self.sim.current_allocation_node = self.sim.repair_module.handle_event(
                            ev, self.sim.tasks, self.sim.precedence_constraints, self.sim.current_allocation_node
                        )
                elif event.key == pygame.K_h:
                    if self.sim.tasks:
                        from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
                        new_desired = list(self.sim.tasks[0].desired_traits)
                        new_desired[5] = 700.0
                        ev = RepairEvent(
                            event_type=EventType.INCREASED_TRAITS,
                            timestamp=self.sim.sim_time,
                            task_id=self.sim.tasks[0].id,
                            details={"new_desired_traits": new_desired}
                        )
                        self.sim.recent_events.append(ev)
                        self.sim.current_allocation_node = self.sim.repair_module.handle_event(
                            ev, self.sim.tasks, self.sim.precedence_constraints, self.sim.current_allocation_node
                        )
                elif event.key == pygame.K_f:
                    drones = self.sim.fleet.get_robots_by_species("drone")
                    if drones:
                        from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
                        ev = RepairEvent(
                            event_type=EventType.AGENT_FAILURE,
                            timestamp=self.sim.sim_time,
                            robot_id=drones[0].id,
                            details={"reason": "simulated_hardware_fault"}
                        )
                        self.sim.recent_events.append(ev)
                        self.sim.current_allocation_node = self.sim.repair_module.handle_event(
                            ev, self.sim.tasks, self.sim.precedence_constraints, self.sim.current_allocation_node
                        )
                elif event.key == pygame.K_n:
                    from warehouse_ditags.targeted_repair.event import RepairEvent, EventType
                    new_r = self.sim.fleet.add_robot("iwhub", x=10.0, y=8.0)
                    ev = RepairEvent(
                        event_type=EventType.NEW_AGENT,
                        timestamp=self.sim.sim_time,
                        robot_id=new_r.id,
                        details={"species": "iwhub"}
                    )
                    self.sim.recent_events.append(ev)
                    self.sim.current_allocation_node = self.sim.repair_module.handle_event(
                        ev, self.sim.tasks, self.sim.precedence_constraints, self.sim.current_allocation_node
                    )
        return True
