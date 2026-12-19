"""
Pygame 2D Real-Time Visualizer, Telemetry Inspector & Offscreen Frame Renderer for D-ITAGS.

Renders:
- Industrial warehouse architecture: metric floor grid, perimeter walls, dock bays, multi-bay storage racks,
  doorway clearance thresholds, vertical pallet stacks in staging slots, and inductive drone helipads.
- SE(2) yaw-oriented heterogeneous robots:
    * Forklifts with hydraulic masts, dual front forks, roll-cage, carried pallet, and FAULT hazard overlay.
    * iw.hub AMRs with drive wheel pods, LiDAR status arc, and top deck payload rendering.
    * Aerial Drones with spinning quad-rotors, alpha-blended camera FOV cone, wireless coalition guidance beam,
      and floating battery charge gauge.
- Breadcrumb motion trails, species-colored PRM trajectories, and optional PRM roadmap graph overlay.
- Side Telemetry & Bottleneck Inspector Panel: live APR / NSQ / TETAQ gauges, Makespan C(sigma),
  per-species fleet health, 3-stage pipeline counters, closed-form role-shift diagnostics, and repair event feed.
- Supports both interactive desktop display (`offscreen=False`) and headless offscreen capture (`offscreen=True`).
"""

import os
import math
from typing import Optional, Tuple, List
import numpy as np
import pygame
from warehouse_ditags.simulation.simulator import WarehouseSimulator
from warehouse_ditags.robots.robot import Robot, RobotState
from warehouse_ditags.environment.pallet import Pallet, PalletColor, PalletState


class WarehouseRenderer:
    """
    Real-time 2D graphical display and headless frame renderer for D-ITAGS warehouse execution.
    """

    def __init__(
        self,
        simulator: WarehouseSimulator,
        screen_width: int = 1400,
        screen_height: int = 920,
        offscreen: bool = False
    ):
        self.sim = simulator
        self.offscreen = offscreen
        if offscreen and "SDL_VIDEODRIVER" not in os.environ:
            os.environ["SDL_VIDEODRIVER"] = "dummy"

        self.screen_width = screen_width
        self.screen_height = screen_height
        self.sidebar_width = 380
        self.hud_height = 70
        self.map_view_width = screen_width - self.sidebar_width   # 1020 px -> 17.0 px/m
        self.map_view_height = screen_height - self.hud_height    # 850 px  -> 17.0 px/m

        self.scale_x = self.map_view_width / simulator.warehouse_map.width
        self.scale_y = self.map_view_height / simulator.warehouse_map.height

        self.paused: bool = False
        self.speed_multiplier: float = 1.0
        self.show_prm_graph: bool = False
        self._snapshot_counter: int = 0

        pygame.init()
        pygame.font.init()

        if offscreen:
            self.screen = pygame.Surface((screen_width, screen_height))
        else:
            pygame.display.set_caption("D-ITAGS: Heterogeneous Multi-Robot Warehouse & Adaptive Role Reallocation")
            self.screen = pygame.display.set_mode((screen_width, screen_height))

        self.clock = pygame.time.Clock()
        self.font_xs = pygame.font.SysFont("DejaVu Sans", 11)
        self.font_sm = pygame.font.SysFont("DejaVu Sans", 12)
        self.font_sm_bold = pygame.font.SysFont("DejaVu Sans", 12, bold=True)
        self.font = pygame.font.SysFont("DejaVu Sans", 14)
        self.font_bold = pygame.font.SysFont("DejaVu Sans", 14, bold=True)
        self.title_font = pygame.font.SysFont("DejaVu Sans", 16, bold=True)

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """
        Converts SE(2) continuous coordinates (origin bottom-left) to screen pixel coordinates (origin top-left).
        """
        sx = int(round(x * self.scale_x))
        sy = int(round((self.sim.warehouse_map.height - y) * self.scale_y))
        return sx, sy

    def _rot_pt(self, cx: float, cy: float, lx: float, ly: float, yaw_world: float) -> Tuple[int, int]:
        """Rotates local robot-frame point (lx forward, ly left in screen pixels) to screen pixels."""
        # World +Y is screen -Y, so world yaw maps to screen rotation -yaw_world
        c = math.cos(-yaw_world)
        s = math.sin(-yaw_world)
        rx = cx + lx * c - ly * s
        ry = cy + lx * s + ly * c
        return int(round(rx)), int(round(ry))

    @staticmethod
    def _short_robot_label(robot_id: str) -> str:
        if robot_id.startswith("forklift_"):
            return f"FL-{robot_id.split('_')[-1]}"
        if robot_id.startswith("iwhub_"):
            return f"IW-{robot_id.split('_')[-1]}"
        if robot_id.startswith("drone_"):
            return f"DR-{robot_id.split('_')[-1]}"
        return robot_id

    def capture_frame_rgb(self) -> np.ndarray:
        """Returns the current rendered screen as an (H, W, 3) uint8 RGB NumPy array."""
        arr = pygame.surfarray.array3d(self.screen)
        return np.transpose(arr, (1, 0, 2)).copy()

    def save_snapshot(self, output_path: Optional[str] = None) -> str:
        """Saves a high-resolution PNG snapshot of the current simulation view."""
        if output_path is None:
            self._snapshot_counter += 1
            out_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "experiments", "results"
            )
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, f"sim_snapshot_{self._snapshot_counter:02d}.png")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        pygame.image.save(self.screen, output_path)
        return output_path

    def render(self) -> None:
        """Draws the complete warehouse floor, robots, trajectories, sidebar telemetry, and bottom bar."""
        self.screen.fill((236, 240, 244))

        self._draw_floor_and_zones()
        if self.show_prm_graph:
            self._draw_prm_overlay()
        self._draw_architecture_and_racks()
        self._draw_staging_slots()
        self._draw_charging_pads()
        self._draw_pallets()
        self._draw_paths_and_beams()
        self._draw_robots()
        self._draw_map_legend_overlay()
        self._draw_sidebar()
        self._draw_bottom_bar()

        if not self.offscreen:
            pygame.display.flip()

    def _draw_floor_and_zones(self) -> None:
        """Draws industrial concrete metric grid and semantic operational zones."""
        w_m = self.sim.warehouse_map.width
        h_m = self.sim.warehouse_map.height

        # 1. Semantic Zones
        zone_styles = {
            "Receiving": ((218, 234, 250), (140, 178, 218), "RECEIVING DOCK (INBOUND)"),
            "Staging": ((253, 243, 215), (218, 190, 130), "STAGING & VERTICAL STACKING"),
            "Narrow_Aisle_A": ((225, 242, 230), (155, 198, 168), "NARROW AISLE A  [<0.8m AMR/DRONE]"),
            "Narrow_Aisle_B": ((225, 242, 230), (155, 198, 168), "NARROW AISLE B  [<0.8m AMR/DRONE]"),
            "Narrow_Aisle_C": ((225, 242, 230), (155, 198, 168), "NARROW AISLE C  [<0.8m AMR/DRONE]"),
            "Narrow_Aisle_D": ((225, 242, 230), (155, 198, 168), "NARROW AISLE D  [<0.8m AMR/DRONE]"),
            "Delivery": ((236, 226, 246), (185, 162, 208), "OUTBOUND DELIVERY BAY"),
            "Charging_Pad": ((220, 233, 240), (145, 180, 198), "DRONE INDUCTIVE CHARGING ZONE"),
        }

        for z in self.sim.warehouse_map.zones:
            x1, y1 = self.world_to_screen(z.x_min, z.y_max)
            x2, y2 = self.world_to_screen(z.x_max, z.y_min)
            rect = pygame.Rect(x1, y1, x2 - x1, y2 - y1)
            fill_c, border_c, label_txt = zone_styles.get(
                z.name, (z.color_rgb, (175, 180, 188), z.name.replace("_", " ").upper())
            )
            pygame.draw.rect(self.screen, fill_c, rect, border_radius=4)
            pygame.draw.rect(self.screen, border_c, rect, 1, border_radius=4)

            if z.is_narrow_aisle:
                # Subtle AGV centerline guide track inside narrow aisles
                _, cy = self.world_to_screen(z.x_min, (z.y_min + z.y_max) / 2.0)
                for gx_m in range(7, 54, 3):
                    gx1, _ = self.world_to_screen(gx_m, 0)
                    gx2, _ = self.world_to_screen(gx_m + 1.4, 0)
                    pygame.draw.line(self.screen, (182, 214, 192), (gx1, cy), (gx2, cy), 1)
                lbl = self.font_xs.render(label_txt, True, (72, 110, 84))
                self.screen.blit(lbl, (x1 + 8, y1 + 4))
            else:
                lbl = self.font_sm_bold.render(label_txt, True, (75, 85, 98))
                self.screen.blit(lbl, (x1 + 8, y1 + 6))

        # 2. Subtle 5m metric grid lines & axis ticks
        for xm in range(5, int(w_m), 5):
            sx, _ = self.world_to_screen(xm, 0)
            col = (206, 212, 220) if xm % 10 == 0 else (224, 228, 234)
            pygame.draw.line(self.screen, col, (sx, 18), (sx, self.map_view_height - 18), 1)
        for ym in range(5, int(h_m), 5):
            _, sy = self.world_to_screen(0, ym)
            col = (206, 212, 220) if ym % 10 == 0 else (224, 228, 234)
            pygame.draw.line(self.screen, col, (18, sy), (self.map_view_width - 18, sy), 1)

        # Dock loading bay markings on left Receiving wall
        for bay_y in (35.5, 39.5, 43.5):
            bx1, by1 = self.world_to_screen(1.0, bay_y + 1.3)
            bx2, by2 = self.world_to_screen(3.4, bay_y - 1.3)
            pygame.draw.rect(self.screen, (180, 205, 232), pygame.Rect(bx1, by1, bx2 - bx1, by2 - by1), 1)

    def _draw_architecture_and_racks(self) -> None:
        """Draws perimeter walls, multi-bay industrial storage racks, doorway thresholds, and support pillars."""
        w_m = self.sim.warehouse_map.width
        h_m = self.sim.warehouse_map.height

        # 1. Outer 1.0m Concrete Perimeter Walls
        wall_c = (52, 58, 70)
        wall_boxes = [
            (0.0, w_m, 0.0, 1.0),
            (0.0, w_m, h_m - 1.0, h_m),
            (0.0, 1.0, 0.0, h_m),
            (w_m - 1.0, w_m, 0.0, h_m),
        ]
        for x1, x2, y1, y2 in wall_boxes:
            sx1, sy1 = self.world_to_screen(x1, y2)
            sx2, sy2 = self.world_to_screen(x2, y1)
            pygame.draw.rect(self.screen, wall_c, pygame.Rect(sx1, sy1, sx2 - sx1, sy2 - sy1))

        # Metric coordinate ruler ticks on perimeter walls
        for xm in range(10, int(w_m), 10):
            sx, _ = self.world_to_screen(xm, 0)
            t_lbl = self.font_xs.render(f"{xm}m", True, (205, 214, 226))
            self.screen.blit(t_lbl, (sx - 10, self.map_view_height - 15))
        for ym in range(10, int(h_m), 10):
            _, sy = self.world_to_screen(0, ym)
            t_lbl = self.font_xs.render(f"{ym}m", True, (205, 214, 226))
            self.screen.blit(t_lbl, (2, sy - 6))

        # 2. Caution Doorway Thresholds between Staging and Narrow Aisle A
        doorways = [(1.2, 5.8), (18.2, 23.8), (36.2, 41.8), (54.2, 58.8)]
        for dx1, dx2 in doorways:
            sx1, sy1 = self.world_to_screen(dx1, 30.8)
            sx2, sy2 = self.world_to_screen(dx2, 30.0)
            d_rect = pygame.Rect(sx1, sy1, sx2 - sx1, max(4, sy2 - sy1))
            pygame.draw.rect(self.screen, (245, 208, 95), d_rect)
            for hx in range(sx1, sx2, 10):
                pygame.draw.line(self.screen, (90, 75, 30), (hx, sy1), (min(sx2, hx + 5), sy2), 2)

        # 3. Industrial Storage Rack Dividers (segmented into 2.0m rack bays)
        dividers = [
            (6.0, 54.0, 16.0, 17.0),
            (6.0, 54.0, 20.5, 21.5),
            (6.0, 54.0, 25.0, 26.0),
            (6.0, 18.0, 29.8, 31.0),
            (24.0, 36.0, 29.8, 31.0),
            (42.0, 54.0, 29.8, 31.0),
        ]
        for x1, x2, y1, y2 in dividers:
            sx1, sy1 = self.world_to_screen(x1, y2)
            sx2, sy2 = self.world_to_screen(x2, y1)
            r_rect = pygame.Rect(sx1, sy1, sx2 - sx1, sy2 - sy1)
            pygame.draw.rect(self.screen, (64, 73, 88), r_rect, border_radius=2)
            pygame.draw.rect(self.screen, (38, 44, 54), r_rect, 2, border_radius=2)
            # Draw individual 2m rack bays & cross-bracing
            bay_px = max(8, int(round(2.0 * self.scale_x)))
            for bx in range(sx1 + bay_px, sx2, bay_px):
                pygame.draw.line(self.screen, (115, 128, 146), (bx, sy1 + 1), (bx, sy2 - 1), 1)
            pygame.draw.line(self.screen, (145, 160, 180), (sx1 + 2, (sy1 + sy2) // 2), (sx2 - 2, (sy1 + sy2) // 2), 1)

        # 4. Structural Support Columns (with safety hazard collar)
        for cx, cy, cr in self.sim.warehouse_map.columns:
            scx, scy = self.world_to_screen(cx, cy)
            s_radius = max(5, int(round(cr * self.scale_x)))
            pygame.draw.circle(self.screen, (180, 185, 192), (scx + 2, scy + 2), s_radius + 2)
            pygame.draw.circle(self.screen, (238, 182, 42), (scx, scy), s_radius + 2)
            pygame.draw.circle(self.screen, (48, 54, 64), (scx, scy), s_radius)
            pygame.draw.circle(self.screen, (120, 130, 145), (scx - 2, scy - 2), max(2, s_radius // 3))

    def _draw_staging_slots(self) -> None:
        """Draws Staging Area vertical stacking pads with individual stacked pallet layers."""
        for slot in self.sim.warehouse_map.staging_slots:
            sx, sy = self.world_to_screen(slot.x, slot.y)
            pad_rect = pygame.Rect(sx - 20, sy - 20, 40, 40)
            pygame.draw.rect(self.screen, (242, 232, 205), pad_rect, border_radius=4)
            pygame.draw.rect(self.screen, (130, 110, 75), pad_rect, 2, border_radius=4)

            # Corner alignment brackets
            for dx in (-18, 12):
                for dy in (-18, 12):
                    pygame.draw.rect(self.screen, (85, 72, 50), pygame.Rect(sx + dx, sy + dy, 6, 6), 1)

            # Draw visually stacked pallet layers (bottom to top offset)
            for idx, p in enumerate(slot.pallets[:slot.max_stack]):
                off = idx * 3
                p_rect = pygame.Rect(sx - 10 + off // 2, sy + 4 - off, 18, 10)
                pygame.draw.rect(self.screen, p.color.rgb, p_rect, border_radius=2)
                pygame.draw.rect(self.screen, (25, 25, 25), p_rect, 1, border_radius=2)

            # Slot ID + capacity gauge bar
            lbl = self.font_xs.render(f"{slot.slot_id.upper()} [{slot.count}/{slot.max_stack}]", True, (65, 58, 45))
            self.screen.blit(lbl, (sx - 28, sy + 23))
            bar_bg = pygame.Rect(sx - 20, sy + 37, 40, 4)
            pygame.draw.rect(self.screen, (205, 198, 180), bar_bg, border_radius=2)
            if slot.count > 0:
                fill_w = int(40 * min(1.0, slot.count / float(slot.max_stack)))
                fill_c = (46, 160, 67) if slot.count < slot.max_stack else (218, 82, 48)
                pygame.draw.rect(self.screen, fill_c, pygame.Rect(sx - 20, sy + 37, fill_w, 4), border_radius=2)

    def _draw_charging_pads(self) -> None:
        """Draws inductive wireless drone landing pads with active charging glow."""
        drones = self.sim.fleet.get_robots_by_species("drone")
        pad_xs = [42.0, 46.5, 51.0, 55.0]
        for idx, px_m in enumerate(pad_xs):
            sx, sy = self.world_to_screen(px_m, 5.5)
            is_occupied_charging = any(
                d.state == RobotState.CHARGING and math.hypot(d.x - px_m, d.y - 5.5) < 2.2
                for d in drones
            )
            if is_occupied_charging:
                pulse = int(4 + 3 * math.sin(self.sim.sim_time * 6.0))
                glow = pygame.Surface((56, 56), pygame.SRCALPHA)
                pygame.draw.circle(glow, (34, 197, 94, 75), (28, 28), 20 + pulse)
                self.screen.blit(glow, (sx - 28, sy - 28))

            ring_c = (22, 163, 74) if is_occupied_charging else (70, 115, 140)
            pygame.draw.circle(self.screen, (238, 245, 248), (sx, sy), 17)
            pygame.draw.circle(self.screen, ring_c, (sx, sy), 17, 2)
            pygame.draw.circle(self.screen, ring_c, (sx, sy), 12, 1)
            h_lbl = self.font_sm_bold.render("H", True, ring_c)
            self.screen.blit(h_lbl, (sx - 4, sy - 7))

    def _draw_prm_overlay(self) -> None:
        """Draws translucent PRM roadmap vertices and edges when toggled via [G]."""
        overlay = pygame.Surface((self.map_view_width, self.map_view_height), pygame.SRCALPHA)
        layer_styles = [
            ("ground_wide", (235, 130, 40, 40), (235, 130, 40, 110)),
            ("ground_narrow", (40, 120, 215, 35), (40, 120, 215, 105)),
        ]
        for pkey, edge_c, node_c in layer_styles:
            nodes = self.sim.prm_planner.nodes.get(pkey, [])
            adj = self.sim.prm_planner.adj.get(pkey, {})
            for i, nbrs in adj.items():
                p1 = self.world_to_screen(nodes[i][0], nodes[i][1])
                for j, _ in nbrs:
                    if j > i:
                        p2 = self.world_to_screen(nodes[j][0], nodes[j][1])
                        pygame.draw.line(overlay, edge_c, p1, p2, 1)
            for nx, ny in nodes:
                sp = self.world_to_screen(nx, ny)
                pygame.draw.circle(overlay, node_c, sp, 2)
        self.screen.blit(overlay, (0, 0))

    def _draw_pallet_icon(self, px: int, py: int, pallet: Pallet, scale: float = 1.0) -> None:
        """Renders a stylized cargo pallet box with wooden slats and heavy weight badge."""
        base_sz = 14 if not pallet.is_heavy() else 17
        sz = max(10, int(round(base_sz * scale)))
        half = sz // 2
        rect = pygame.Rect(px - half, py - half, sz, sz)
        pygame.draw.rect(self.screen, (40, 40, 45), rect.move(1, 1), border_radius=2)
        pygame.draw.rect(self.screen, pallet.color.rgb, rect, border_radius=2)
        pygame.draw.rect(self.screen, (255, 255, 255), rect.inflate(-4, -4), 1, border_radius=1)
        pygame.draw.rect(self.screen, (20, 24, 30), rect, 1, border_radius=2)
        if pallet.is_heavy():
            h_lbl = self.font_xs.render("H", True, (255, 255, 255))
            self.screen.blit(h_lbl, (px - 4, py - 6))

    def _draw_pallets(self) -> None:
        """Draws unlifted floor and aisle-stored pallets (stacked & carried pallets render on slots/robots)."""
        stacked_ids = {
            p.id
            for slot in self.sim.warehouse_map.staging_slots
            for p in slot.pallets
        }
        for pallet in self.sim.pallets:
            if pallet.lifted_by_robot_id is not None or pallet.id in stacked_ids:
                continue
            px, py = self.world_to_screen(pallet.current_x, pallet.current_y)
            self._draw_pallet_icon(px, py, pallet)

    def _draw_paths_and_beams(self) -> None:
        """Draws robot breadcrumb trails, planned PRM trajectories, and aerial coalition beams."""
        trail_surf = pygame.Surface((self.map_view_width, self.map_view_height), pygame.SRCALPHA)

        species_colors = {
            "forklift": (234, 118, 25),
            "iwhub": (37, 99, 235),
            "drone": (6, 182, 212),
        }

        for r_id, robot in self.sim.fleet.robots.items():
            base_c = species_colors.get(robot.species_name, (100, 120, 150))

            # 1. Fading historical breadcrumb trail
            if len(robot.trail) >= 2 and robot.state != RobotState.FAILED:
                n_pts = len(robot.trail)
                for idx in range(n_pts - 1):
                    p1 = self.world_to_screen(robot.trail[idx][0], robot.trail[idx][1])
                    p2 = self.world_to_screen(robot.trail[idx + 1][0], robot.trail[idx + 1][1])
                    alpha = int(20 + 85 * ((idx + 1) / n_pts))
                    pygame.draw.line(trail_surf, (*base_c, alpha), p1, p2, 2)

            # 2. Planned PRM trajectory ahead of robot
            if robot.current_path and robot.path_index < len(robot.current_path) and robot.state != RobotState.FAILED:
                rx, ry = self.world_to_screen(robot.x, robot.y)
                rem_pts = [self.world_to_screen(p[0], p[1]) for p in robot.current_path[robot.path_index:]]
                pts = [(rx, ry)] + rem_pts
                if len(pts) >= 2:
                    pygame.draw.lines(self.screen, base_c, False, pts, 2)
                    gx, gy = pts[-1]
                    pygame.draw.circle(self.screen, base_c, (gx, gy), 5, 2)
                    pygame.draw.circle(self.screen, (255, 255, 255), (gx, gy), 2)

            # 3. Aerial-to-Ground Coalition Guidance Beam
            if robot.is_aerial and robot.partner_robot_id and robot.partner_robot_id in self.sim.fleet.robots:
                partner = self.sim.fleet.robots[robot.partner_robot_id]
                p_dr = self.world_to_screen(robot.x, robot.y)
                p_gr = self.world_to_screen(partner.x, partner.y)
                dist_px = math.hypot(p_gr[0] - p_dr[0], p_gr[1] - p_dr[1])
                if dist_px > 4:
                    steps = max(3, int(dist_px // 10))
                    phase_shift = int(self.sim.sim_time * 8.0) % 2
                    for s in range(steps):
                        if (s + phase_shift) % 2 == 0:
                            t1 = s / steps
                            t2 = min(1.0, (s + 0.65) / steps)
                            x1 = int(p_dr[0] + t1 * (p_gr[0] - p_dr[0]))
                            y1 = int(p_dr[1] + t1 * (p_gr[1] - p_dr[1]))
                            x2 = int(p_dr[0] + t2 * (p_gr[0] - p_dr[0]))
                            y2 = int(p_dr[1] + t2 * (p_gr[1] - p_dr[1]))
                            pygame.draw.line(trail_surf, (0, 215, 255, 195), (x1, y1), (x2, y2), 2)

        self.screen.blit(trail_surf, (0, 0))

    def _draw_robots(self) -> None:
        """Draws SE(2) yaw-oriented ground vehicles first, followed by aerial drones overhead."""
        pallet_dict = {p.id: p for p in self.sim.pallets}
        ground_robots = [r for r in self.sim.fleet.robots.values() if not r.is_aerial]
        aerial_robots = [r for r in self.sim.fleet.robots.values() if r.is_aerial]

        for robot in ground_robots:
            rx, ry = self.world_to_screen(robot.x, robot.y)
            if robot.species_name == "forklift":
                self._draw_forklift(rx, ry, robot, pallet_dict)
            else:
                self._draw_iwhub(rx, ry, robot, pallet_dict)
            self._draw_robot_badge(rx, ry, robot)

        for drone in aerial_robots:
            rx, ry = self.world_to_screen(drone.x, drone.y)
            self._draw_drone(rx, ry, drone)
            self._draw_robot_badge(rx, ry, drone)

    def _draw_forklift(self, rx: int, ry: int, robot: Robot, pallet_dict: dict) -> None:
        """Draws an SE(2) yaw-rotated industrial forklift with hydraulic mast, forks, and fault state."""
        yaw = robot.yaw
        is_failed = (robot.state == RobotState.FAILED)

        if is_failed:
            # Pulsing red hazard aura around failed forklift
            pulse = int(3 + 2 * math.sin(self.sim.sim_time * 6.0))
            aura = pygame.Surface((48, 48), pygame.SRCALPHA)
            pygame.draw.circle(aura, (220, 38, 38, 70), (24, 24), 17 + pulse)
            self.screen.blit(aura, (rx - 24, ry - 24))

        # Dual steel front tines (local +X forward)
        fork_c = (95, 100, 110) if is_failed else (60, 68, 78)
        for side_y in (-5, 5):
            f_start = self._rot_pt(rx, ry, 9, side_y, yaw)
            f_tip = self._rot_pt(rx, ry, 19, side_y, yaw)
            pygame.draw.line(self.screen, fork_c, f_start, f_tip, 3)

        # Carried pallet riding on front forks
        if not is_failed and robot.carrying_pallet_id and robot.carrying_pallet_id in pallet_dict:
            fp_x, fp_y = self._rot_pt(rx, ry, 14, 0, yaw)
            self._draw_pallet_icon(fp_x, fp_y, pallet_dict[robot.carrying_pallet_id], scale=0.88)

        # Main forklift chassis polygon
        body_pts = [
            self._rot_pt(rx, ry, -11, -8, yaw),
            self._rot_pt(rx, ry, 9, -8, yaw),
            self._rot_pt(rx, ry, 9, 8, yaw),
            self._rot_pt(rx, ry, -11, 8, yaw),
        ]
        body_c = (88, 92, 100) if is_failed else (242, 124, 24)
        border_c = (220, 38, 38) if is_failed else (30, 34, 42)
        pygame.draw.polygon(self.screen, body_c, body_pts)
        pygame.draw.polygon(self.screen, border_c, body_pts, 2)

        # Rear counterweight & front hydraulic mast bar
        cw_pts = [
            self._rot_pt(rx, ry, -11, -7, yaw),
            self._rot_pt(rx, ry, -6, -7, yaw),
            self._rot_pt(rx, ry, -6, 7, yaw),
            self._rot_pt(rx, ry, -11, 7, yaw),
        ]
        pygame.draw.polygon(self.screen, (52, 56, 64), cw_pts)
        m1 = self._rot_pt(rx, ry, 9, -9, yaw)
        m2 = self._rot_pt(rx, ry, 9, 9, yaw)
        pygame.draw.line(self.screen, (25, 28, 34), m1, m2, 3)

        # Overhead operator roll-cage
        cab_pts = [
            self._rot_pt(rx, ry, -4, -5, yaw),
            self._rot_pt(rx, ry, 5, -5, yaw),
            self._rot_pt(rx, ry, 5, 5, yaw),
            self._rot_pt(rx, ry, -4, 5, yaw),
        ]
        pygame.draw.polygon(self.screen, (40, 44, 52), cab_pts, 1)

        if is_failed:
            pygame.draw.line(self.screen, (239, 68, 68), (rx - 8, ry - 8), (rx + 8, ry + 8), 3)
            pygame.draw.line(self.screen, (239, 68, 68), (rx - 8, ry + 8), (rx + 8, ry - 8), 3)

    def _draw_iwhub(self, rx: int, ry: int, robot: Robot, pallet_dict: dict) -> None:
        """Draws an SE(2) yaw-rotated iw.hub compact autonomous mobile robot (AMR)."""
        yaw = robot.yaw
        is_failed = (robot.state == RobotState.FAILED)

        # Side drive wheel pods
        for side_y in (-8, 8):
            w1 = self._rot_pt(rx, ry, -5, side_y, yaw)
            w2 = self._rot_pt(rx, ry, 5, side_y, yaw)
            pygame.draw.line(self.screen, (28, 32, 38), w1, w2, 3)

        # Compact AMR platform polygon (beveled front nose)
        hull_pts = [
            self._rot_pt(rx, ry, -9, -7, yaw),
            self._rot_pt(rx, ry, 6, -7, yaw),
            self._rot_pt(rx, ry, 10, -4, yaw),
            self._rot_pt(rx, ry, 10, 4, yaw),
            self._rot_pt(rx, ry, 6, 7, yaw),
            self._rot_pt(rx, ry, -9, 7, yaw),
        ]
        hull_c = (90, 96, 108) if is_failed else (30, 88, 205)
        pygame.draw.polygon(self.screen, hull_c, hull_pts)
        pygame.draw.polygon(self.screen, (235, 244, 255), hull_pts, 1)

        # Front LiDAR / status LED strip
        led_c = (52, 211, 153) if robot.state != RobotState.IDLE else (56, 189, 248)
        l1 = self._rot_pt(rx, ry, 8, -4, yaw)
        l2 = self._rot_pt(rx, ry, 8, 4, yaw)
        pygame.draw.line(self.screen, led_c, l1, l2, 2)

        # Central lift deck circle
        pygame.draw.circle(self.screen, (20, 56, 140), (rx, ry), 4)

        # Carried pallet riding centered on AMR top deck
        if not is_failed and robot.carrying_pallet_id and robot.carrying_pallet_id in pallet_dict:
            self._draw_pallet_icon(rx, ry, pallet_dict[robot.carrying_pallet_id], scale=0.85)

    def _draw_drone(self, rx: int, ry: int, drone: Robot) -> None:
        """Draws an aerial surveillance quadcopter with FOV camera cone, spinning rotors, and battery bar."""
        fov_radius = int(round(4.4 * self.scale_x))
        fov_surface = pygame.Surface((fov_radius * 2, fov_radius * 2), pygame.SRCALPHA)
        if drone.state == RobotState.CHARGING:
            cone_c = (34, 197, 94, 42)
        elif drone.state == RobotState.LOW_BATTERY:
            cone_c = (239, 68, 68, 42)
        else:
            cone_c = (6, 182, 212, 42)
        pygame.draw.circle(fov_surface, cone_c, (fov_radius, fov_radius), fov_radius)
        pygame.draw.circle(fov_surface, (*cone_c[:3], 95), (fov_radius, fov_radius), fov_radius, 1)
        self.screen.blit(fov_surface, (rx - fov_radius, ry - fov_radius))

        # Quadcopter diagonal arms & rotor discs
        arm_offsets = [(-9, -9), (-9, 9), (9, -9), (9, 9)]
        spin = self.sim.sim_time * 16.0
        rotor_surf = pygame.Surface((40, 40), pygame.SRCALPHA)
        for ox, oy in arm_offsets:
            pygame.draw.line(self.screen, (30, 41, 59), (rx, ry), (rx + ox, ry + oy), 2)
            pygame.draw.circle(rotor_surf, (14, 165, 233, 110), (20 + ox, 20 + oy), 6)
            pygame.draw.circle(rotor_surf, (15, 23, 42, 190), (20 + ox, 20 + oy), 6, 1)
            bx = int(round(5 * math.cos(spin + ox)))
            by = int(round(5 * math.sin(spin + oy)))
            pygame.draw.line(
                rotor_surf, (240, 249, 255, 210),
                (20 + ox - bx, 20 + oy - by),
                (20 + ox + bx, 20 + oy + by), 1
            )
        self.screen.blit(rotor_surf, (rx - 20, ry - 20))

        core_c = (34, 197, 94) if drone.state == RobotState.CHARGING else (6, 182, 212)
        pygame.draw.circle(self.screen, (15, 23, 42), (rx, ry), 5)
        pygame.draw.circle(self.screen, core_c, (rx, ry), 3)

        # Battery charge gauge above drone
        if drone.drone_battery:
            pct = drone.drone_battery.battery_percentage
            bar_w = 26
            bar_c = (34, 197, 94) if pct > 40 else ((245, 158, 11) if pct > 20 else (239, 68, 68))
            pygame.draw.rect(self.screen, (30, 41, 59), pygame.Rect(rx - 13, ry - 21, bar_w, 5), border_radius=2)
            fill = max(1, int(round((bar_w - 2) * (pct / 100.0))))
            pygame.draw.rect(self.screen, bar_c, pygame.Rect(rx - 12, ry - 20, fill, 3), border_radius=1)

    def _draw_robot_badge(self, rx: int, ry: int, robot: Robot) -> None:
        """Draws a compact high-contrast ID tag below each robot."""
        short_id = self._short_robot_label(robot.id)
        if robot.state == RobotState.FAILED:
            txt = f"{short_id} FAULT"
            bg_c = (185, 28, 28, 220)
            fg_c = (255, 255, 255)
        elif robot.state == RobotState.CHARGING:
            txt = f"{short_id} CHG"
            bg_c = (21, 128, 61, 215)
            fg_c = (255, 255, 255)
        else:
            txt = short_id
            bg_c = (15, 23, 42, 185)
            fg_c = (241, 245, 249)

        lbl = self.font_xs.render(txt, True, fg_c)
        w, h = lbl.get_size()
        pill = pygame.Surface((w + 8, h + 2), pygame.SRCALPHA)
        pygame.draw.rect(pill, bg_c, pygame.Rect(0, 0, w + 8, h + 2), border_radius=3)
        self.screen.blit(pill, (rx - (w + 8) // 2, ry + 13))
        self.screen.blit(lbl, (rx - w // 2, ry + 14))

    def _draw_map_legend_overlay(self) -> None:
        """Draws a compact translucent legend chip in the top-right corner of the warehouse viewport."""
        panel = pygame.Surface((268, 52), pygame.SRCALPHA)
        pygame.draw.rect(panel, (15, 23, 42, 195), pygame.Rect(0, 0, 268, 52), border_radius=6)

        items = [
            ((242, 124, 24), "Forklift (Stack/Trans)"),
            ((30, 88, 205), "iw.hub (Sort/Trans)"),
            ((6, 182, 212), "Drone (Cam/Beacon)"),
            ((220, 53, 69), "Pallets (R/G/B, H=150kg)"),
        ]
        for idx, (col, text) in enumerate(items):
            cx = 10 + (idx % 2) * 132
            cy = 9 + (idx // 2) * 22
            pygame.draw.circle(panel, col, (cx + 5, cy + 7), 5)
            lbl = self.font_xs.render(text, True, (226, 232, 240))
            panel.blit(lbl, (cx + 14, cy + 1))

        self.screen.blit(panel, (self.map_view_width - 282, 20))

    def _draw_gauge_bar(
        self,
        x: int,
        y: int,
        w: int,
        label: str,
        value: float,
        color: Tuple[int, int, int]
    ) -> None:
        """Draws a labeled horizontal metric gauge in the telemetry sidebar."""
        lbl = self.font_sm.render(label, True, (203, 213, 225))
        val_lbl = self.font_sm_bold.render(f"{value:.3f}", True, color)
        self.screen.blit(lbl, (x, y))
        self.screen.blit(val_lbl, (x + w - val_lbl.get_width(), y))
        bar_bg = pygame.Rect(x, y + 17, w, 7)
        pygame.draw.rect(self.screen, (45, 55, 72), bar_bg, border_radius=3)
        fill_w = int(round(w * max(0.0, min(1.0, value))))
        if fill_w > 0:
            pygame.draw.rect(self.screen, color, pygame.Rect(x, y + 17, fill_w, 7), border_radius=3)

    def _draw_sidebar(self) -> None:
        """Renders the right-hand Telemetry, Fleet Health, Pipeline, and Repair Inspector panel."""
        sx = self.map_view_width
        sw = self.sidebar_width
        pygame.draw.rect(self.screen, (18, 23, 33), pygame.Rect(sx, 0, sw, self.map_view_height))
        pygame.draw.line(self.screen, (56, 68, 88), (sx, 0), (sx, self.map_view_height), 2)

        pad = sx + 16
        cw = sw - 32

        # Header
        hdr = self.title_font.render("D-ITAGS TELEMETRY INSPECTOR", True, (248, 250, 252))
        self.screen.blit(hdr, (pad, 14))
        status_txt = "PAUSED" if self.paused else f"LIVE  ({self.speed_multiplier:.1f}x)"
        status_c = (251, 191, 36) if self.paused else (52, 211, 153)
        st_lbl = self.font_sm_bold.render(status_txt, True, status_c)
        self.screen.blit(st_lbl, (sx + sw - st_lbl.get_width() - 16, 16))

        # Card 1: D-ITAGS Optimization Metrics
        c1 = pygame.Rect(pad, 44, cw, 168)
        pygame.draw.rect(self.screen, (28, 35, 49), c1, border_radius=7)
        pygame.draw.rect(self.screen, (51, 65, 85), c1, 1, border_radius=7)

        node = self.sim.current_allocation_node
        apr_val = node.apr if node else 0.0
        nsq_val = node.nsq if node else 0.0
        tetaq_val = node.tetaq if node else 0.0
        ms_val = node.schedule.makespan if (node and node.schedule) else 0.0

        self.screen.blit(self.font_bold.render(f"Sim Time: {self.sim.sim_time:6.1f}s", True, (56, 189, 248)), (pad + 12, 54))
        self.screen.blit(self.font_bold.render(f"Makespan C(σ): {ms_val:6.1f}s", True, (251, 191, 36)), (pad + 178, 54))
        lat_lbl = self.font_xs.render(
            f"Solver Latency: {self.sim.last_repair_latency_ms:.1f} ms  |  Repairs: {self.sim.repair_count}",
            True, (148, 163, 184)
        )
        self.screen.blit(lat_lbl, (pad + 12, 76))

        apr_c = (74, 222, 128) if apr_val <= 1e-4 else (248, 113, 113)
        self._draw_gauge_bar(pad + 12, 98, cw - 24, "APR  (Trait Deficit Eq. 1)", apr_val, apr_c)
        self._draw_gauge_bar(pad + 12, 130, cw - 24, "NSQ  (Schedule Quality Eq. 2)", nsq_val, (129, 140, 248))
        self._draw_gauge_bar(pad + 12, 162, cw - 24, "TETAQ (α·APR + (1-α)·NSQ Eq. 3)", tetaq_val, (232, 121, 249))

        # Card 2: Heterogeneous Fleet Status
        c2 = pygame.Rect(pad, 222, cw, 162)
        pygame.draw.rect(self.screen, (28, 35, 49), c2, border_radius=7)
        pygame.draw.rect(self.screen, (51, 65, 85), c2, 1, border_radius=7)
        self.screen.blit(self.font_sm_bold.render("HETEROGENEOUS FLEET HEALTH", True, (226, 232, 240)), (pad + 12, 232))

        species_rows = [
            ("forklift", "Forklifts (Stack/Trans)", (242, 124, 24)),
            ("iwhub", "iw.hub AMRs (Sort/Trans)", (59, 130, 246)),
            ("drone", "Aerial Drones (Cam/Nav)", (6, 182, 212)),
        ]
        for r_idx, (sp_key, sp_title, sp_col) in enumerate(species_rows):
            ry = 256 + r_idx * 41
            r_list = self.sim.fleet.get_robots_by_species(sp_key)
            n_tot = len(r_list)
            n_failed = sum(1 for r in r_list if r.state == RobotState.FAILED)
            n_chg = sum(1 for r in r_list if r.state in (RobotState.CHARGING, RobotState.LOW_BATTERY))
            n_busy = sum(1 for r in r_list if r.is_operational and r.state != RobotState.IDLE)
            n_op = n_tot - n_failed - n_chg

            pygame.draw.circle(self.screen, sp_col, (pad + 18, ry + 8), 5)
            self.screen.blit(self.font_sm_bold.render(sp_title, True, (241, 245, 249)), (pad + 30, ry))
            stat_s = f"Busy {n_busy}/{n_op}"
            if n_chg > 0:
                stat_s += f" | Chg {n_chg}"
            if n_failed > 0:
                stat_s += f" | Fault {n_failed}"
            s_lbl = self.font_xs.render(stat_s, True, (248, 113, 113) if n_failed > 0 else (148, 163, 184))
            self.screen.blit(s_lbl, (pad + cw - s_lbl.get_width() - 12, ry + 2))

            bar_bg = pygame.Rect(pad + 12, ry + 21, cw - 24, 6)
            pygame.draw.rect(self.screen, (45, 55, 72), bar_bg, border_radius=3)
            if n_tot > 0:
                busy_w = int(round((cw - 24) * (n_busy / float(n_tot))))
                fail_w = int(round((cw - 24) * (n_failed / float(n_tot))))
                if busy_w > 0:
                    pygame.draw.rect(self.screen, sp_col, pygame.Rect(pad + 12, ry + 21, busy_w, 6), border_radius=3)
                if fail_w > 0:
                    pygame.draw.rect(
                        self.screen, (220, 38, 38),
                        pygame.Rect(pad + cw - 12 - fail_w, ry + 21, fail_w, 6), border_radius=3
                    )

        # Card 3: 3-Stage Mission Pipeline & Bottleneck Role Reallocation
        c3 = pygame.Rect(pad, 394, cw, 198)
        pygame.draw.rect(self.screen, (28, 35, 49), c3, border_radius=7)
        pygame.draw.rect(self.screen, (51, 65, 85), c3, 1, border_radius=7)
        self.screen.blit(
            self.font_sm_bold.render(
                f"WORKFLOW PIPELINE  ({self.sim.completed_tasks_count}/{len(self.sim.tasks)} Tasks)",
                True, (226, 232, 240)
            ),
            (pad + 12, 404)
        )

        stages = [
            ("transport", "1. Transport (Dock -> Staging)", (66, 133, 244)),
            ("stacking", "2. Vertical Stacking (FL Only)", (234, 67, 53)),
            ("sorting", "3. Narrow-Aisle Sorting (IW Only)", (52, 168, 83)),
        ]
        for s_idx, (st_key, st_label, st_col) in enumerate(stages):
            sy = 430 + s_idx * 30
            st_tasks = [t for t in self.sim.tasks if t.task_type == st_key]
            done_c = sum(1 for t in st_tasks if t.is_completed)
            act_c = sum(1 for t in st_tasks if t.is_in_progress)
            tot_c = len(st_tasks)
            pygame.draw.rect(self.screen, st_col, pygame.Rect(pad + 12, sy + 3, 8, 12), border_radius=2)
            self.screen.blit(self.font_sm.render(st_label, True, (203, 213, 225)), (pad + 26, sy))
            cnt_lbl = self.font_sm_bold.render(f"{done_c}/{tot_c} (act:{act_c})", True, (241, 245, 249))
            self.screen.blit(cnt_lbl, (pad + cw - cnt_lbl.get_width() - 12, sy))

        # Bottleneck Role Shift Diagnostics
        diag = self.sim.repair_module.analyze_bottleneck_and_role_shift(
            self.sim.tasks, disruption_time=self.sim.sim_time
        )
        pygame.draw.line(self.screen, (51, 65, 85), (pad + 12, 524), (pad + cw - 12, 524), 1)
        p_iw_pct = diag["optimal_iw_transport_share"] * 100.0
        role_mode = "ROLE SHIFT ACTIVE" if diag["trigger_reallocation"] else "BALANCED FLEET"
        role_c = (251, 191, 36) if diag["trigger_reallocation"] else (74, 222, 128)
        self.screen.blit(self.font_xs.render(f"Bottleneck Policy: {role_mode}", True, role_c), (pad + 12, 532))
        self.screen.blit(
            self.font_xs.render(
                f"Excl. Load -> FL Stack: {diag['beta_fl_excl']:.1f}s  |  IW Sort: {diag['beta_iw_excl']:.1f}s",
                True, (148, 163, 184)
            ),
            (pad + 12, 550)
        )
        self.screen.blit(
            self.font_xs.render(
                f"Analytical iw.hub Transport Share p*: {p_iw_pct:.0f}%",
                True, (125, 211, 252)
            ),
            (pad + 12, 568)
        )

        # Card 4: Recent Disruption & Targeted Repair Log
        c4 = pygame.Rect(pad, 602, cw, self.map_view_height - 614)
        pygame.draw.rect(self.screen, (28, 35, 49), c4, border_radius=7)
        pygame.draw.rect(self.screen, (51, 65, 85), c4, 1, border_radius=7)
        self.screen.blit(self.font_sm_bold.render("TARGETED REPAIR EVENT FEED", True, (226, 232, 240)), (pad + 12, 612))

        if not self.sim.recent_events:
            self.screen.blit(
                self.font_sm.render("Nominal execution — no disruptions triggered.", True, (134, 239, 172)),
                (pad + 12, 640)
            )
        else:
            ev_colors = {
                "agent_failure": (248, 113, 113),
                "task_delay": (251, 191, 36),
                "increased_traits": (192, 132, 252),
                "new_agent": (74, 222, 128),
                "agent_degraded": (251, 146, 60),
            }
            recent = list(reversed(self.sim.recent_events[-5:]))
            for idx, ev in enumerate(recent):
                ey = 638 + idx * 38
                if ey + 32 > self.map_view_height - 14:
                    break
                ec = ev_colors.get(ev.event_type.value, (148, 163, 184))
                pygame.draw.rect(self.screen, (38, 47, 64), pygame.Rect(pad + 10, ey, cw - 20, 33), border_radius=4)
                pygame.draw.rect(self.screen, ec, pygame.Rect(pad + 10, ey, 4, 33), border_radius=2)

                target_str = ev.robot_id or ev.task_id or "system"
                line1 = f"[{ev.timestamp:5.1f}s] {ev.event_type.value.upper()} -> {target_str}"
                self.screen.blit(self.font_xs.render(line1[:48], True, ec), (pad + 20, ey + 3))

                det = ev.details or {}
                if "iw_share" in det:
                    desc = f"Adaptive Role Shift: p*={int(det['iw_share']*100)}%, offloaded={det.get('offloaded', 0)}"
                elif "delay_seconds" in det:
                    desc = f"Duration +{det['delay_seconds']}s ({det.get('cause', 'delay')}) -> MILP repair"
                elif "reason" in det:
                    desc = f"Cause: {det['reason']} -> Warm-start GBFS repair"
                else:
                    desc = f"Incremental graph repair ({det.get('cause', 'online')})"
                self.screen.blit(self.font_xs.render(desc[:50], True, (203, 213, 225)), (pad + 20, ey + 17))

    def _draw_bottom_bar(self) -> None:
        """Draws the bottom interactive control bar and live summary banner."""
        bar_rect = pygame.Rect(0, self.map_view_height, self.screen_width, self.hud_height)
        pygame.draw.rect(self.screen, (15, 20, 28), bar_rect)
        pygame.draw.line(
            self.screen, (56, 68, 88),
            (0, self.map_view_height), (self.screen_width, self.map_view_height), 2
        )

        stored_pallets = sum(1 for p in self.sim.pallets if p.state == PalletState.STORED)
        staged_pallets = sum(1 for p in self.sim.pallets if p.state == PalletState.STAGED)
        banner = (
            f"D-ITAGS Warehouse Engine  |  Pallets Active: {len(self.sim.pallets)} "
            f"(Staged: {staged_pallets}, Stored in Aisles: {stored_pallets})  |  "
            f"PRM Cache Entries: {len(self.sim.prm_planner.path_cache._cache)}"
        )
        self.screen.blit(self.font_bold.render(banner, True, (241, 245, 249)), (18, self.map_view_height + 12))

        controls = (
            "Controls:  [Space] Pause/Resume   [+/-] Speed   [K] Fail Forklift (Role Shift)   "
            "[F] Drone Low-Batt   [D] Delay Task   [H] Spawn Heavy Pallet   [N] Add iw.hub   "
            "[G] Toggle PRM   [S] Snapshot   [Esc] Quit"
        )
        self.screen.blit(self.font_sm.render(controls, True, (148, 163, 184)), (18, self.map_view_height + 40))

    def handle_events(self) -> bool:
        """
        Processes Pygame keyboard inputs for interactive simulation control & disruption injection.
        """
        from warehouse_ditags.targeted_repair.event import RepairEvent, EventType

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    self.speed_multiplier = min(8.0, self.speed_multiplier * 2.0)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.speed_multiplier = max(0.25, self.speed_multiplier * 0.5)
                elif event.key == pygame.K_g:
                    self.show_prm_graph = not self.show_prm_graph
                elif event.key == pygame.K_s:
                    saved = self.save_snapshot()
                    print(f"Saved snapshot: {saved}")
                elif event.key == pygame.K_k:
                    failed = self.sim.trigger_forklift_disruption(
                        num_failures=1, use_adaptive_reallocation=True
                    )
                    if failed:
                        print(f"Triggered Forklift failure on {failed} -> Adaptive Role Reallocation executed.")
                elif event.key == pygame.K_d:
                    active_tasks = [t for t in self.sim.tasks if not t.is_completed]
                    if active_tasks:
                        ev = RepairEvent(
                            event_type=EventType.TASK_DELAY,
                            timestamp=self.sim.sim_time,
                            task_id=active_tasks[0].id,
                            details={"delay_seconds": 10.0, "cause": "manual_delay_injection"}
                        )
                        self.sim._apply_repair_event(ev)
                elif event.key == pygame.K_h:
                    heavy_p = Pallet(
                        id=f"pallet_heavy_{len(self.sim.pallets) + 1}",
                        weight=150.0,
                        color=PalletColor.RED,
                        current_x=10.0,
                        current_y=44.5,
                        state=PalletState.ARRIVED
                    )
                    self.sim.pallets.append(heavy_p)
                    self.sim._create_tasks_for_pallet(heavy_p)
                    self.sim._dispatch_robot_routes()
                elif event.key == pygame.K_f:
                    op_drones = [
                        d for d in self.sim.fleet.get_robots_by_species("drone")
                        if d.is_operational
                    ]
                    if op_drones:
                        target_d = op_drones[0]
                        if target_d.drone_battery:
                            target_d.drone_battery.battery_percentage = 18.0
                        ev = RepairEvent(
                            event_type=EventType.AGENT_FAILURE,
                            timestamp=self.sim.sim_time,
                            robot_id=target_d.id,
                            details={"reason": "low_battery_rtb"}
                        )
                        self.sim.event_generator.reported_low_battery.add(target_d.id)
                        self.sim._apply_repair_event(ev)
                elif event.key == pygame.K_n:
                    new_r = self.sim.fleet.add_robot("iwhub", x=10.0, y=7.5)
                    ev = RepairEvent(
                        event_type=EventType.NEW_AGENT,
                        timestamp=self.sim.sim_time,
                        robot_id=new_r.id,
                        details={"species": "iwhub", "reason": "fleet_expansion"}
                    )
                    self.sim._apply_repair_event(ev)
                    self.sim._dispatch_robot_routes()
        return True
