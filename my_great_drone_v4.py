from collections import deque
import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class EKFParameters:
    # 1. Initial state covariance P_0 (3x3): uncertainty on your first GPS/compass fix
    P0: Optional[np.ndarray] = field(
        default_factory=lambda: np.array([
            [19.06, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ], dtype=float)
    )

    # 2. Process noise covariance Q_odom (3x3): variance per step of [dx, dy, dtheta]
    #    when integrating measured_velocity() and measured_angular_velocity()
    Q_odom: Optional[np.ndarray] = field(
        default_factory=lambda: np.array([
            [9.0912043460644043, -0.12357971278014309, -0.0021310484238447822],
            [-0.12357971278014309, 5.7039193333697253, 0.012788907760779366],
            [-0.0021310484238447822, 0.0126788907760779366, 0.009020021475923287],
        ], dtype=float)
    )

    # 3. Process noise covariance Q_cmd (3x3): variance per step of [dx, dy, dtheta]
    #    when falling back to command-based kinematic integration
    Q_cmd: Optional[np.ndarray] = field(
        default_factory=lambda: np.array([
            [80.6156169, -2.9560744, -0.0143950],
            [20.760744, 100.826821, 0.0884006],
            [-0.0143950, 0.084006, 0.009551],
        ], dtype=float)
    )

    # 4. Measurement noise covariance R_gps (2x2): variance of measured_gps_position() [x, y]
    R_gps: Optional[np.ndarray] = field(
        default_factory=lambda: np.array([
            [96.9197975, 25.3863899],
            [35.3863899, 426.0378856],
        ], dtype=float)
    )

    # 5. Measurement noise covariance R_compass (1x1): variance of measured_compass_angle() [theta]
    R_compass: Optional[np.ndarray] = field(
        default_factory=lambda: np.array([[0.00488863]], dtype=float)
    )

    # 6. Command-to-step-displacement gains (used ONLY in command fallback when odometer is None):
    #    Steady-state or per-step displacement per unit command [-1, 1]
    cmd_linear_gain_free: Optional[float] = 10.0       # px/step per unit forward/lateral command (unloaded)
    cmd_linear_gain_carrying: Optional[float] = 7.5    # px/step per unit forward/lateral command (carrying)
    cmd_angular_gain: Optional[float] = 0.171          # rad/step per unit rotation command

    # 7. Frame convention flag for measured_velocity():
    #    True if measured_velocity() is in world frame (dx, dy);
    #    False if measured_velocity() is in drone body frame (v_forward, v_lateral)
    velocity_is_world_frame: Optional[bool] = True


@dataclass
class MappingParameters:
    """Tunable parameters for log-odds occupancy grid mapping and obstacle inflation."""

    # World bounds in pixels, centered at (0, 0) (covers largest simulator maps up to 1819x1350 px)
    width_px: float = 1900.0
    height_px: float = 1400.0

    # Grid cell size in px/cell (drone radius is ~15 px)
    resolution: float = 10.0

    # Log-odds sensor model increments
    l_occ: float = 0.85   # increment for an occupied LiDAR endpoint
    l_free: float = -0.40 # decrement for free cells along a LiDAR ray

    # Clamping bounds to prevent log-odds lock-in
    l_min: float = -5.0
    l_max: float = 5.0

    # Log-odds classification thresholds (values in between remain unknown)
    occ_threshold: float = 0.65
    free_threshold: float = -0.65

    # LiDAR max range parameters (rays within max_range_margin of lidar_max_range trace free space only)
    lidar_max_range: float = 300.0
    max_range_margin: float = 2.0

    # Obstacle inflation parameters (applied only on a separate planning mask)
    drone_radius_px: float = 15.0
    inflation_ratio: float = 1.4

    # Snapshot export settings
    snapshot_step: int = 300
    output_image_path: str = "occupancy_grid_step300.png"
    output_npy_path: str = "occupancy_grid_step300.npy"


@dataclass
class PlanningParameters:
    """Tunable parameters for 8-connected grid A* path planning."""

    # When False, only explored-free cells (log_odds <= free_threshold) outside inflated obstacles are traversable
    allow_unknown_cells: bool = False

    # Multiplier applied to step cost when traversing unknown cells if allow_unknown_cells=True
    unknown_cell_penalty: float = 3.0

    # Forbid diagonal moves when either adjacent cardinal cell is blocked
    prevent_diagonal_corner_cutting: bool = True

    # Maximum BFS search radius (in cells) to snap start/goal onto the nearest traversable cell
    snap_search_radius_cells: int = 8

    # Output paths for the step-300 A* snapshot
    output_image_path: str = "occupancy_grid_astar_step300.png"
    output_npy_path: str = "occupancy_grid_astar_step300.npy"


def _bresenham(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Return integer grid cells along the line from (x0, y0) to (x1, y1) inclusive."""
    cells: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0

    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy

    return cells


class OccupancyGrid:
    """2D log-odds occupancy grid with separate inflated obstacle mask for planning."""

    def __init__(self, params: MappingParameters) -> None:
        self.params = params
        self.nx = int(math.ceil(params.width_px / params.resolution))
        self.ny = int(math.ceil(params.height_px / params.resolution))
        self.origin_x = -0.5 * self.nx * params.resolution
        self.origin_y = -0.5 * self.ny * params.resolution
        self.log_odds = np.zeros((self.ny, self.nx), dtype=np.float32)

    def world_to_grid(self, x_px: float, y_px: float) -> Tuple[int, int]:
        """Convert world coordinates (px) to grid indices (ix, iy)."""
        ix = int(math.floor((x_px - self.origin_x) / self.params.resolution))
        iy = int(math.floor((y_px - self.origin_y) / self.params.resolution))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        """Convert grid indices (ix, iy) to cell-center world coordinates (px)."""
        x_px = self.origin_x + (ix + 0.5) * self.params.resolution
        y_px = self.origin_y + (iy + 0.5) * self.params.resolution
        return x_px, y_px

    def _in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def update(
        self,
        est_pos: np.ndarray,
        est_angle: float,
        lidar_values: Optional[np.ndarray],
        lidar_rays_angles: Optional[np.ndarray],
    ) -> None:
        """Integrate a LiDAR scan into the raw log-odds grid."""
        if lidar_values is None or lidar_rays_angles is None:
            return

        x0, y0 = float(est_pos[0]), float(est_pos[1])
        ix0, iy0 = self.world_to_grid(x0, y0)
        max_hit_dist = self.params.lidar_max_range - self.params.max_range_margin

        for dist, rel_angle in zip(lidar_values, lidar_rays_angles):
            d = float(dist)
            if not math.isfinite(d) or d <= 0.0:
                continue

            is_hit = d < max_hit_dist
            trace_dist = min(d, self.params.lidar_max_range)
            world_angle = float(est_angle) + float(rel_angle)

            end_x = x0 + trace_dist * math.cos(world_angle)
            end_y = y0 + trace_dist * math.sin(world_angle)
            ix1, iy1 = self.world_to_grid(end_x, end_y)

            ray_cells = _bresenham(ix0, iy0, ix1, iy1)
            free_cells = ray_cells[:-1] if is_hit else ray_cells
            for cx, cy in free_cells:
                if self._in_bounds(cx, cy):
                    self.log_odds[cy, cx] += self.params.l_free

            if is_hit and self._in_bounds(ix1, iy1):
                self.log_odds[iy1, ix1] += self.params.l_occ

        np.clip(self.log_odds, self.params.l_min, self.params.l_max, out=self.log_odds)

    def get_inflated_obstacle_mask(self) -> np.ndarray:
        """Return a boolean planning mask with occupied cells dilated by the safety margin."""
        raw_occ = self.log_odds >= self.params.occ_threshold
        inflation_px = self.params.inflation_ratio * self.params.drone_radius_px
        radius_cells = max(1, int(math.ceil(inflation_px / self.params.resolution)))

        yy, xx = np.ogrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
        structure = (xx * xx + yy * yy) <= (radius_cells * radius_cells)
        return binary_dilation(raw_occ, structure=structure)

    def save_snapshot(
        self,
        trajectory: List[np.ndarray],
        current_angle: float,
        return_path: Optional[List[np.ndarray]] = None,
        output_image_path: Optional[str] = None,
        output_npy_path: Optional[str] = None,
    ) -> None:
        """Export raw log-odds (.npy) and a high-contrast visualization (.png) with trajectory and A* path."""
        img_path = output_image_path or self.params.output_image_path
        npy_path = output_npy_path or self.params.output_npy_path
        np.save(npy_path, self.log_odds)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        raw_occ = self.log_odds >= self.params.occ_threshold
        explored_free = self.log_odds <= self.params.free_threshold
        inflated = self.get_inflated_obstacle_mask()
        safety_margin = inflated & ~raw_occ

        rgb = np.full((self.ny, self.nx, 3), 160, dtype=np.uint8)  # Unknown: neutral gray
        rgb[explored_free] = [235, 250, 255]                        # Explored-free: light cyan
        rgb[safety_margin] = [255, 165, 0]                          # Inflated margin: orange
        rgb[raw_occ] = [30, 10, 10]                                 # Raw occupied: dark red/black

        extent = [
            self.origin_x,
            self.origin_x + self.nx * self.params.resolution,
            self.origin_y,
            self.origin_y + self.ny * self.params.resolution,
        ]

        fig, ax = plt.subplots(figsize=(10, 7.5))
        ax.imshow(rgb, origin="lower", extent=extent, interpolation="nearest")

        legend_handles = [
            Patch(facecolor=np.array([160, 160, 160]) / 255.0, label="Unknown"),
            Patch(facecolor=np.array([235, 250, 255]) / 255.0, edgecolor="gray", label="Explored Free"),
            Patch(facecolor=np.array([30, 10, 10]) / 255.0, label="Occupied Wall"),
            Patch(facecolor=np.array([255, 165, 0]) / 255.0, label="Inflated Margin"),
        ]

        if trajectory:
            pts = np.asarray(trajectory, dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], color="dodgerblue", linewidth=1.8, zorder=3)
            ax.plot(
                pts[0, 0],
                pts[0, 1],
                marker="s",
                color="limegreen",
                markeredgecolor="black",
                markersize=7,
                zorder=4,
            )
            cx, cy = float(pts[-1, 0]), float(pts[-1, 1])
            ax.plot(
                cx,
                cy,
                marker="o",
                color="#0055ff",
                markeredgecolor="black",
                markersize=7,
                zorder=5,
            )
            arrow_len = 35.0
            ax.arrow(
                cx,
                cy,
                arrow_len * math.cos(current_angle),
                arrow_len * math.sin(current_angle),
                head_width=15.0,
                head_length=15.0,
                fc="#0055ff",
                ec="#0055ff",
                zorder=5,
            )
            legend_handles.extend([
                plt.Line2D([0], [0], color="dodgerblue", linewidth=1.8, label="EKF Trajectory"),
                plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="limegreen", markeredgecolor="black", markersize=7, label="Start Pos"),
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0055ff", markeredgecolor="black", markersize=7, label="Current Pos"),
            ])

        if return_path:
            rpts = np.asarray(return_path, dtype=float)
            ax.plot(
                rpts[:, 0],
                rpts[:, 1],
                color="magenta",
                linewidth=2.2,
                linestyle="--",
                zorder=6,
            )
            legend_handles.append(
                plt.Line2D([0], [0], color="magenta", linewidth=2.2, linestyle="--", label="A* Return Path")
            )

        ax.legend(handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.9)

        inflation_px = self.params.inflation_ratio * self.params.drone_radius_px
        ax.set_title(
            f"Occupancy Grid + A* (Step {self.params.snapshot_step}) | "
            f"{self.nx}x{self.ny} cells @ {self.params.resolution:.1f} px/cell | "
            f"Inflation: {inflation_px:.1f} px",
            fontsize=10,
        )
        ax.set_xlabel("World X (px)")
        ax.set_ylabel("World Y (px)")
        ax.grid(color="gray", linestyle=":", linewidth=0.4, alpha=0.4)

        fig.savefig(img_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


class AStarPlanner:
    """8-connected grid A* path planner operating on the inflated OccupancyGrid."""

    _NEIGHBORS: Tuple[Tuple[int, int, float], ...] = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    def __init__(
        self,
        occ_grid: OccupancyGrid,
        map_params: MappingParameters,
        plan_params: PlanningParameters,
    ) -> None:
        self.occ_grid = occ_grid
        self.map_params = map_params
        self.plan_params = plan_params

    def _build_traversable_mask(self) -> np.ndarray:
        """Build boolean C-space traversability mask (ny, nx)."""
        traversable = ~self.occ_grid.get_inflated_obstacle_mask()
        if not self.plan_params.allow_unknown_cells:
            traversable = traversable & (self.occ_grid.log_odds <= self.map_params.free_threshold)
        return traversable

    def _snap_to_nearest_free(
        self,
        row: int,
        col: int,
        traversable: np.ndarray,
    ) -> Optional[Tuple[int, int]]:
        """Snap (row, col) to the nearest traversable cell via BFS within snap_search_radius_cells."""
        ny, nx = traversable.shape
        r0 = max(0, min(ny - 1, row))
        c0 = max(0, min(nx - 1, col))

        if traversable[r0, c0]:
            return (r0, c0)

        max_r = self.plan_params.snap_search_radius_cells
        queue: deque[Tuple[int, int]] = deque([(r0, c0)])
        visited = {(r0, c0)}

        while queue:
            r, c = queue.popleft()
            for dr, dc, _ in self._NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < ny and 0 <= nc < nx) or (nr, nc) in visited:
                    continue
                if math.hypot(nr - r0, nc - c0) > max_r:
                    continue
                if traversable[nr, nc]:
                    return (nr, nc)
                visited.add((nr, nc))
                queue.append((nr, nc))

        return None

    @staticmethod
    def _octile_heuristic(r: int, c: int, goal_r: int, goal_c: int) -> float:
        dr = abs(goal_r - r)
        dc = abs(goal_c - c)
        return (dr + dc) + (math.sqrt(2.0) - 2.0) * min(dr, dc)

    def plan(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> List[np.ndarray]:
        """Compute shortest collision-free path from start_xy to goal_xy in world coordinates (px)."""
        traversable = self._build_traversable_mask()
        ny, nx = traversable.shape

        start_ix, start_iy = self.occ_grid.world_to_grid(float(start_xy[0]), float(start_xy[1]))
        goal_ix, goal_iy = self.occ_grid.world_to_grid(float(goal_xy[0]), float(goal_xy[1]))

        start_rc = self._snap_to_nearest_free(start_iy, start_ix, traversable)
        if start_rc is None:
            print("[WARN] A* planner: start position could not snap to any traversable cell.")
            return []

        goal_rc = self._snap_to_nearest_free(goal_iy, goal_ix, traversable)
        if goal_rc is None:
            print("[WARN] A* planner: goal position could not snap to any traversable cell.")
            return []

        if start_rc == goal_rc:
            wx, wy = self.occ_grid.grid_to_world(goal_rc[1], goal_rc[0])
            return [np.array([wx, wy], dtype=float)]

        goal_r, goal_c = goal_rc
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = [
            (self._octile_heuristic(start_rc[0], start_rc[1], goal_r, goal_c), 0.0, start_rc)
        ]
        g_score: Dict[Tuple[int, int], float] = {start_rc: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = set()

        while open_heap:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal_rc:
                cell_path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    cell_path.append(cur)
                cell_path.reverse()
                return [
                    np.array(self.occ_grid.grid_to_world(c, r), dtype=float)
                    for r, c in cell_path
                ]

            closed.add(cur)
            r, c = cur

            for dr, dc, base_cost in self._NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < ny and 0 <= nc < nx) or (nr, nc) in closed:
                    continue
                if not traversable[nr, nc]:
                    continue

                if self.plan_params.prevent_diagonal_corner_cutting and dr != 0 and dc != 0:
                    if not (traversable[r + dr, c] and traversable[r, c + dc]):
                        continue

                step_cost = base_cost
                if (
                    self.plan_params.allow_unknown_cells
                    and self.occ_grid.log_odds[nr, nc] > self.map_params.free_threshold
                ):
                    step_cost *= self.plan_params.unknown_cell_penalty

                tentative_g = cur_g + step_cost
                nxt = (nr, nc)
                if tentative_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = cur
                    f_val = tentative_g + self._octile_heuristic(nr, nc, goal_r, goal_c)
                    heapq.heappush(open_heap, (f_val, tentative_g, nxt))

        print("[WARN] A* planner: no valid collision-free path found between start and goal.")
        return []


class DroneEKF(DroneAbstract):
    def __init__(
        self,
        params: Optional[EKFParameters] = None,
        map_params: Optional[MappingParameters] = None,
        plan_params: Optional[PlanningParameters] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if params is None:
            params = EKFParameters()
        self._validate_params(params)
        self.params = params

        self.map_params = map_params if map_params is not None else MappingParameters()
        self.plan_params = plan_params if plan_params is not None else PlanningParameters()
        self.occ_grid = OccupancyGrid(self.map_params)
        self.planner = AStarPlanner(self.occ_grid, self.map_params, self.plan_params)
        self.snapshot_saved = False
        self.trajectory: List[np.ndarray] = []

        self.x = np.zeros(3, dtype=float)
        self.P = params.P0.copy()
        self.initialized = False
        self.step_count = 0
        self.last_cmd = {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}
        self.last_est = None

    @staticmethod
    def _validate_params(params: EKFParameters) -> None:
        missing = [k for k, v in vars(params).items() if v is None]
        if missing:
            raise ValueError(f"EKFParameters missing required values: {missing}")

    def initialize_if_needed(
        self,
        gps: Optional[np.ndarray],
        compass: Optional[float],
    ) -> bool:
        if self.initialized:
            return True

        if gps is not None and compass is not None:
            self.x[0] = float(gps[0])
            self.x[1] = float(gps[1])
            self.x[2] = wrap_angle(float(compass))
            self.P = self.params.P0.copy()
            self.initialized = True
            return True

        return False

    def predict(
        self,
        measured_vel: Optional[np.ndarray],
        measured_ang_vel: Optional[float],
        last_cmd: dict,
        is_carrying: bool,
    ) -> None:
        if not self.initialized:
            return

        theta = self.x[2]
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        if measured_vel is not None and measured_ang_vel is not None:
            vx = float(measured_vel[0])
            vy = float(measured_vel[1])
            omega = float(measured_ang_vel)

            if self.params.velocity_is_world_frame:
                self.x[0] += vx
                self.x[1] += vy
                self.x[2] = wrap_angle(theta + omega)
                F = np.eye(3)
            else:
                # Body-frame velocity rotated into world frame
                self.x[0] += vx * cos_t - vy * sin_t
                self.x[1] += vx * sin_t + vy * cos_t
                self.x[2] = wrap_angle(theta + omega)
                F = np.array([
                    [1.0, 0.0, -vx * sin_t - vy * cos_t],
                    [0.0, 1.0, vx * cos_t - vy * sin_t],
                    [0.0, 0.0, 1.0],
                ])

            Q = self.params.Q_odom

        else:
            # Fallback when velocity/odometer sensors return None
            gain = (
                self.params.cmd_linear_gain_carrying
                if is_carrying
                else self.params.cmd_linear_gain_free
            )
            v_fwd = float(last_cmd.get("forward", 0.0)) * gain
            v_lat = float(last_cmd.get("lateral", 0.0)) * gain
            omega = float(last_cmd.get("rotation", 0.0)) * self.params.cmd_angular_gain

            self.x[0] += v_fwd * cos_t - v_lat * sin_t
            self.x[1] += v_fwd * sin_t + v_lat * cos_t
            self.x[2] = wrap_angle(theta + omega)

            F = np.array([
                [1.0, 0.0, -v_fwd * sin_t - v_lat * cos_t],
                [0.0, 1.0, v_fwd * cos_t - v_lat * sin_t],
                [0.0, 0.0, 1.0],
            ])
            Q = self.params.Q_cmd

        self.P = F @ self.P @ F.T + Q

    def update_gps(self, gps: Optional[np.ndarray]) -> None:
        if not self.initialized or gps is None:
            return

        z = np.array([float(gps[0]), float(gps[1])])
        H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])

        y = z - H @ self.x
        S = H @ self.P @ H.T + self.params.R_gps
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.params.R_gps @ K.T

    def update_compass(self, compass: Optional[float]) -> None:
        if not self.initialized or compass is None:
            return

        z = float(compass)
        H = np.array([[0.0, 0.0, 1.0]])

        y = np.array([wrap_angle(z - self.x[2])])
        S = H @ self.P @ H.T + self.params.R_compass
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y).ravel()
        self.x[2] = wrap_angle(self.x[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.params.R_compass @ K.T

    def update_ekf(
        self,
        gps: Optional[np.ndarray],
        compass: Optional[float],
        measured_vel: Optional[np.ndarray],
        measured_ang_vel: Optional[float],
        last_cmd: dict,
        is_carrying: bool,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        was_initialized = self.initialized
        if not self.initialize_if_needed(gps, compass):
            return self.x[:2].copy(), float(self.x[2]), self.P.copy()

        if not was_initialized:
            return self.x[:2].copy(), float(self.x[2]), self.P.copy()

        self.predict(measured_vel, measured_ang_vel, last_cmd, is_carrying)
        self.update_gps(gps)
        self.update_compass(compass)

        return self.x[:2].copy(), float(self.x[2]), self.P.copy()

    def pre_step(self) -> None:
        super().pre_step()
        self.semantic()._disabled = True

    def define_message_for_all(self):
        return None

    def control(self):
        self.step_count += 1

        est_pos, est_angle, est_P = self.update_ekf(
            gps=self.measured_gps_position(),
            compass=self.measured_compass_angle(),
            measured_vel=self.measured_velocity(),
            measured_ang_vel=self.measured_angular_velocity(),
            last_cmd=self.last_cmd,
            is_carrying=bool(self.grasped_wounded_persons()),
        )
        self.last_est = (self.step_count, est_pos, est_angle, est_P)

        lidar = self.lidar_values()
        ray_angles = self.lidar_rays_angles()
        if self.initialized:
            self.occ_grid.update(est_pos, est_angle, lidar, ray_angles)
            if self.identifier == 0 and self.step_count <= self.map_params.snapshot_step:
                self.trajectory.append(est_pos.copy())

        if (
            self.identifier == 0
            and not self.snapshot_saved
            and self.step_count == self.map_params.snapshot_step
        ):
            return_path: List[np.ndarray] = []
            if self.trajectory:
                return_path = self.planner.plan(start_xy=est_pos, goal_xy=self.trajectory[0])
            path_len_px = sum(
                float(np.linalg.norm(return_path[i] - return_path[i - 1]))
                for i in range(1, len(return_path))
            )
            print(
                f"[A* Return Path @ Step {self.step_count}] "
                f"waypoints={len(return_path)}, length={path_len_px:.1f} px"
            )
            self.occ_grid.save_snapshot(
                self.trajectory,
                est_angle,
                return_path=return_path,
                output_image_path=self.plan_params.output_image_path,
                output_npy_path=self.plan_params.output_npy_path,
            )
            self.snapshot_saved = True

        # 1. LiDAR reactive wall-avoidance guard (prevents collision spikes)
        obstacle_override = False
        fwd_cmd, lat_cmd, rot_cmd = 0.0, 0.0, 0.0

        if lidar is not None and ray_angles is not None:
            front_mask = np.abs(ray_angles) < (math.pi / 2.5)
            min_front_dist = float(np.min(lidar[front_mask]))

            if min_front_dist < 85.0:
                obstacle_override = True
                # Steer toward whichever side (left vs right) has more clearance
                left_clearance = float(np.mean(lidar[ray_angles > 0]))
                right_clearance = float(np.mean(lidar[ray_angles < 0]))
                turn_dir = 1.0 if left_clearance >= right_clearance else -1.0

                fwd_cmd = -0.2 if min_front_dist < 45.0 else 0.15
                lat_cmd = 0.0
                rot_cmd = 0.85 * turn_dir

        # 2. Multi-regime excitation pattern when in clear space (cycles every 240 steps)
        if not obstacle_override:
            phase = (self.step_count // 60) % 4
            t = self.step_count * 0.1

            if phase == 0:
                # Regime A: Straight cruise (tests linear odometry & GPS steady-state)
                fwd_cmd, lat_cmd, rot_cmd = 0.75, 0.0, 0.0
            elif phase == 1:
                # Regime B: Coordinated turn (tests heading-to-position Jacobian coupling)
                fwd_cmd, lat_cmd, rot_cmd = 0.55, 0.0, 0.65
            elif phase == 2:
                # Regime C: Sinusoidal slalom (tests continuous angular acceleration)
                fwd_cmd = 0.65
                lat_cmd = 0.25 * math.cos(t)
                rot_cmd = 0.70 * math.sin(t)
            else:
                # Regime D: Diagonal crab/strafe motion (excites lateral dynamics)
                fwd_cmd, lat_cmd, rot_cmd = 0.45, 0.55, -0.35

        cmd = {
            "forward": float(np.clip(fwd_cmd, -1.0, 1.0)),
            "lateral": float(np.clip(lat_cmd, -1.0, 1.0)),
            "rotation": float(np.clip(rot_cmd, -1.0, 1.0)),
            "grasper": 0,
        }
        self.last_cmd = cmd
        return cmd
