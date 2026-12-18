"""Environment representation for the drone simulator.

An :class:`Environment` owns the canonical occupancy grid, its wall geometry,
a signed distance field (SDF), and all coordinate transforms. Derived data is
built once and cached, so agents never rebuild the grid or re-derive geometry
on every tick.

Conventions
-----------
* ``occupancy`` is a bool ``(rows, cols)`` array; ``True`` means wall.
* World units: x is the column axis, y is the row axis. A cell centre is at
  ``origin + (index + 0.5) * cell``.
* ``sdf`` is positive in free space and negative inside a wall, in world units.
"""

from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Raster / image helpers
# ---------------------------------------------------------------------------


def load_occupancy(path, wall_is_white: bool = True) -> np.ndarray:
    """Load a grayscale image and threshold it into a bool occupancy grid."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {path}")
    # Threshold so antialiased grays do not create junk cells.
    return img > 127 if wall_is_white else img <= 127


def _runs(mask: np.ndarray):
    """Start and end (exclusive) index of each run of True in a 1D bool array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def grid_to_segments(
    occ: np.ndarray, cell: float = 1.0, border: bool = False
) -> np.ndarray:
    """Convert an occupancy grid into wall segments ``[[x0,y0],[x1,y1]]``."""
    rows, cols = occ.shape
    p = np.pad(occ, 1, constant_values=border)

    # Horizontal edges: between row k-1 and row k, at y = k.
    h = p[:-1, 1:-1] != p[1:, 1:-1]  # (rows + 1, cols)
    # Vertical edges: between col k-1 and col k, at x = k.
    v = p[1:-1, :-1] != p[1:-1, 1:]  # (rows, cols + 1)

    segs = []
    for k in range(rows + 1):
        for a, b in zip(*_runs(h[k])):
            segs.append([[a, k], [b, k]])
    for k in range(cols + 1):
        for a, b in zip(*_runs(v[:, k])):
            segs.append([[k, a], [k, b]])

    if not segs:
        return np.zeros((0, 2, 2), dtype=float)
    return np.asarray(segs, dtype=float) * cell


def render_segments(
    segs: np.ndarray, world_size, px_per_unit: float = 0.2
) -> np.ndarray:
    """Debug rendering of wall segments onto a black canvas."""
    w, h = world_size
    canvas = np.zeros((int(h * px_per_unit) + 1, int(w * px_per_unit) + 1, 3), np.uint8)
    for (x0, y0), (x1, y1) in np.asarray(segs) * px_per_unit:
        cv2.line(
            canvas, (round(x0), round(y0)), (round(x1), round(y1)), (255, 255, 255), 2
        )
    return canvas


# ---------------------------------------------------------------------------
# Rasterising segments (used by Environment.from_walls and legacy helpers)
# ---------------------------------------------------------------------------


def _as_segments(walls) -> np.ndarray:
    segs = np.asarray(walls, dtype=float)
    return segs.reshape(-1, 2, 2) if segs.size else np.zeros((0, 2, 2))


def _box_segments(bounds) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    return np.array(
        [
            [[xmin, ymin], [xmax, ymin]],
            [[xmax, ymin], [xmax, ymax]],
            [[xmax, ymax], [xmin, ymax]],
            [[xmin, ymax], [xmin, ymin]],
        ]
    )


def _inside_wall_mask(segs, bounds, centers_x, centers_y) -> np.ndarray:
    """Even-odd ray test: odd number of crossings to the right means blocked."""
    all_segs = np.concatenate([segs, _box_segments(bounds)])
    start, end = all_segs[:, 0], all_segs[:, 1]
    dy = end[:, 1] - start[:, 1]
    safe_dy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)

    mask = np.zeros((len(centers_y), len(centers_x)), dtype=bool)
    for row, y in enumerate(centers_y):
        crosses_row = (start[:, 1] > y) != (end[:, 1] > y)
        cross_x = start[:, 0] + (y - start[:, 1]) * (end[:, 0] - start[:, 0]) / safe_dy
        hits = crosses_row & (cross_x > centers_x[:, None])
        mask[row] = hits.sum(axis=1) % 2 == 1
    return mask


def _near_wall_mask(segs, radius, centers_x, centers_y) -> np.ndarray:
    """True for cells whose centre is within ``radius`` of any wall segment."""
    start = segs[:, 0]
    direction = segs[:, 1] - segs[:, 0]
    length_sq = np.einsum("sj,sj->s", direction, direction)
    length_sq = np.where(length_sq == 0, 1.0, length_sq)

    mask = np.zeros((len(centers_y), len(centers_x)), dtype=bool)
    for row, y in enumerate(centers_y):
        points = np.column_stack([centers_x, np.full(len(centers_x), y)])
        from_start = points[:, None, :] - start[None, :, :]
        t = np.clip(
            np.einsum("ksj,sj->ks", from_start, direction) / length_sq, 0.0, 1.0
        )
        closest = start[None, :, :] + t[..., None] * direction[None, :, :]
        distance = np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)
        mask[row] = distance <= radius
    return mask


def occupancy_from_segments(
    walls, bounds, cell: float = 100.0, radius: float = 0.0
) -> np.ndarray:
    """Turn wall segments into a bool grid (True = blocked)."""
    if cell <= 0:
        raise ValueError("cell must be positive")
    xmin, xmax, ymin, ymax = bounds
    cols = max(1, int(np.ceil((xmax - xmin) / cell)))
    rows = max(1, int(np.ceil((ymax - ymin) / cell)))

    segs = _as_segments(walls)
    if len(segs) == 0:
        return np.zeros((rows, cols), dtype=bool)

    centers_x = xmin + (np.arange(cols) + 0.5) * cell
    centers_y = ymin + (np.arange(rows) + 0.5) * cell
    grid = _inside_wall_mask(segs, bounds, centers_x, centers_y)
    if radius > 0:
        grid |= _near_wall_mask(segs, radius, centers_x, centers_y)
    return grid


def _nearest_indices(old_centers: np.ndarray, new_centers: np.ndarray) -> np.ndarray:
    """Index of the old cell centre nearest to each new cell centre."""
    idx = np.searchsorted(old_centers, new_centers)
    idx = np.clip(idx, 1, len(old_centers) - 1)
    to_left = new_centers - old_centers[idx - 1]
    to_right = old_centers[idx] - new_centers
    return np.where(to_left < to_right, idx - 1, idx)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class Environment:
    """Immutable-in-practice container for map data and coordinate transforms.

    All derived layers (wall segments, SDF, gradients, inflated grids) are
    built once at construction and cached. Agents should hold a reference to
    one instance rather than passing raw arrays around.
    """

    def __init__(
        self,
        occupancy,
        cell: float = 1.0,
        origin=(0.0, 0.0),
        image_path=None,
        border: bool = True,
        walls=None,
    ):
        occ = np.asarray(occupancy, dtype=bool)
        if occ.ndim != 2:
            raise ValueError(f"occupancy must be 2D, got shape {occ.shape}")
        cell = float(cell)
        if cell <= 0:
            raise ValueError("cell must be positive")

        self.occupancy = occ
        self.cell = cell
        self.origin = (float(origin[0]), float(origin[1]))
        self.image_path = str(image_path) if image_path is not None else None
        self.border = bool(border)
        self.walls = (
            _as_segments(walls)
            if walls is not None
            else grid_to_segments(occ, cell=cell, border=self.border)
        )
        self.sdf, self._grad_y, self._grad_x = self._build_layers()
        self._inflated: dict[float, np.ndarray] = {}

    # -- construction ------------------------------------------------------

    @classmethod
    def _from_layers(cls, occupancy, cell, origin, image_path, border, walls, layers):
        """Build an instance from already-computed layers (used by ``scale``)."""
        obj = cls.__new__(cls)
        obj.occupancy = np.asarray(occupancy, dtype=bool)
        obj.cell = float(cell)
        obj.origin = (float(origin[0]), float(origin[1]))
        obj.image_path = str(image_path) if image_path is not None else None
        obj.border = bool(border)
        obj.walls = _as_segments(walls)
        obj.sdf, obj._grad_y, obj._grad_x = layers
        obj._inflated = {}
        return obj

    @classmethod
    def from_image(
        cls, path, cell: float = 100.0, border: bool = True, wall_is_white: bool = True
    ) -> Environment:
        occ = load_occupancy(path, wall_is_white=wall_is_white)
        return cls(occ, cell=cell, origin=(0.0, 0.0), image_path=path, border=border)

    @classmethod
    def from_occupancy(
        cls,
        occ,
        cell: float = 1.0,
        border: bool = False,
        origin=(0.0, 0.0),
        image_path=None,
    ) -> Environment:
        return cls(occ, cell=cell, origin=origin, image_path=image_path, border=border)

    @classmethod
    def from_walls(
        cls, walls, bounds, cell: float = 100.0, clearance: float = 0.0, image_path=None
    ) -> Environment:
        """Build an environment from wall geometry by rasterising it once."""
        segs = _as_segments(walls)
        occ = occupancy_from_segments(segs, bounds, cell, clearance)
        return cls(
            occ,
            cell=cell,
            origin=(bounds[0], bounds[2]),
            image_path=image_path,
            border=True,
            walls=segs,
        )

    # -- transformations ---------------------------------------------------

    def scale(self, factor: float, *, pivot=None) -> Environment:
        """Return a copy whose world geometry is scaled by ``factor``.

        The grid topology is unchanged; only world units change. ``cell``,
        ``bounds``, wall coordinates and SDF values are multiplied by the
        factor. SDF gradients are scale-invariant and are reused. Scaling is
        about ``pivot`` (world origin by default).

        Raises:
            ValueError: if ``factor`` is not positive.
        """
        factor = float(factor)
        if factor <= 0:
            raise ValueError("scale factor must be positive")
        pivot = np.zeros(2) if pivot is None else np.asarray(pivot, dtype=float)

        origin = pivot + (np.asarray(self.origin, dtype=float) - pivot) * factor
        walls = (
            np.zeros((0, 2, 2))
            if len(self.walls) == 0
            else pivot + (self.walls - pivot) * factor
        )
        sdf = (self.sdf * factor).astype(np.float32)

        return type(self)._from_layers(
            self.occupancy.copy(),
            self.cell * factor,
            tuple(origin),
            self.image_path,
            self.border,
            walls,
            (sdf, self._grad_y.copy(), self._grad_x.copy()),
        )

    def resample(
        self, cell: float | None = None, *, factor: float | None = None
    ) -> Environment:
        """Return a copy with a different grid resolution but the same extent.

        Pass either an absolute ``cell`` size or a relative ``factor``. The new
        grid covers the same world bounds. Downsampling is conservative: a new
        cell becomes a wall if any old cell it covers is a wall, so thin walls
        cannot disappear.

        Raises:
            ValueError: if neither or both of ``cell``/``factor`` are given.
        """
        if (cell is None) == (factor is None):
            raise ValueError("pass exactly one of cell or factor")
        new_cell = self.cell * float(factor) if cell is None else float(cell)
        if new_cell <= 0:
            raise ValueError("cell must be positive")

        xmin, xmax, ymin, ymax = self.bounds
        cols = max(1, (round((xmax - xmin) / new_cell)))
        rows = max(1, (round((ymax - ymin) / new_cell)))
        new_cx = xmin + (np.arange(cols) + 0.5) * new_cell
        new_cy = ymin + (np.arange(rows) + 0.5) * new_cell

        old_cx = self.origin[0] + (np.arange(self.shape[1]) + 0.5) * self.cell
        old_cy = self.origin[1] + (np.arange(self.shape[0]) + 0.5) * self.cell
        col_idx = _nearest_indices(old_cx, new_cx)
        row_idx = _nearest_indices(old_cy, new_cy)
        occ = self.occupancy[np.ix_(row_idx, col_idx)].copy()

        if new_cell > self.cell:  # downsampling: keep any wall in the neighbourhood
            span = int(np.ceil(new_cell / self.cell)) - 1
            for dr in range(-span, span + 1):
                for dc in range(-span, span + 1):
                    rr = np.clip(row_idx + dr, 0, self.shape[0] - 1)
                    cc = np.clip(col_idx + dc, 0, self.shape[1] - 1)
                    occ |= self.occupancy[np.ix_(rr, cc)]

        return type(self)(
            occ,
            cell=new_cell,
            origin=self.origin,
            image_path=self.image_path,
            border=self.border,
        )

    def _build_layers(self):
        """Compute the signed distance field and its gradients (once)."""
        padded = np.pad(
            self.occupancy.astype(np.uint8), 1, constant_values=int(self.border)
        )
        free = (padded == 0).astype(np.uint8)
        wall = (padded == 1).astype(np.uint8)
        # OpenCV returns FLT_MAX for a mask with no foreground at all, so cap
        # at the grid diagonal to keep the SDF finite and well behaved.
        cap = float(max(self.shape))
        df = np.minimum(cv2.distanceTransform(free, cv2.DIST_L2, 3)[1:-1, 1:-1], cap)
        dw = np.minimum(cv2.distanceTransform(wall, cv2.DIST_L2, 3)[1:-1, 1:-1], cap)

        # Subtract half a cell so a cell centre's SDF matches the geometric
        # distance to the wall lying on the cell boundary.
        is_free = ~self.occupancy
        sdf = np.where(is_free, df - 0.5, -(dw - 0.5)) * self.cell
        sdf = sdf.astype(np.float32)

        if min(sdf.shape) >= 2:
            gy, gx = np.gradient(sdf, self.cell)
            gy, gx = gy.astype(np.float32), gx.astype(np.float32)
        else:
            gy = np.zeros_like(sdf)
            gx = np.zeros_like(sdf)
        return sdf, gy, gx

    # -- metadata ----------------------------------------------------------

    @property
    def shape(self):
        return self.occupancy.shape

    @property
    def bounds(self):
        rows, cols = self.shape
        ox, oy = self.origin
        return (ox, ox + cols * self.cell, oy, oy + rows * self.cell)

    # -- coordinate transforms --------------------------------------------

    def world_to_cell(self, point, clip: bool = True):
        """World ``(x, y)`` to integer ``(row, col)``."""
        x, y = np.asarray(point, dtype=float)
        col = int(np.floor((x - self.origin[0]) / self.cell))
        row = int(np.floor((y - self.origin[1]) / self.cell))
        if clip:
            row = int(np.clip(row, 0, self.shape[0] - 1))
            col = int(np.clip(col, 0, self.shape[1] - 1))
        return row, col

    def cell_center_world(self, row: int, col: int) -> np.ndarray:
        return np.array(
            [
                self.origin[0] + (col + 0.5) * self.cell,
                self.origin[1] + (row + 0.5) * self.cell,
            ]
        )

    def world_to_px(self, point, px_per_cell: float) -> np.ndarray:
        x, y = np.asarray(point, dtype=float)
        return np.array(
            [
                (x - self.origin[0]) / self.cell * px_per_cell,
                (y - self.origin[1]) / self.cell * px_per_cell,
            ]
        )

    def worlds_to_px(self, points, px_per_cell: float) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        return (pts - np.asarray(self.origin)) / self.cell * px_per_cell

    # -- field queries -----------------------------------------------------

    def _sample(self, field: np.ndarray, point) -> float:
        """Bilinear sample of a cell-centred field at a world position."""
        x, y = np.asarray(point, dtype=float)
        rows, cols = field.shape
        fx = (x - self.origin[0]) / self.cell - 0.5
        fy = (y - self.origin[1]) / self.cell - 0.5
        fx = float(np.clip(fx, 0, cols - 1))
        fy = float(np.clip(fy, 0, rows - 1))
        x0, y0 = int(np.floor(fx)), int(np.floor(fy))
        x1, y1 = min(x0 + 1, cols - 1), min(y0 + 1, rows - 1)
        wx, wy = fx - x0, fy - y0
        return float(
            field[y0, x0] * (1 - wx) * (1 - wy)
            + field[y0, x1] * wx * (1 - wy)
            + field[y1, x0] * (1 - wx) * wy
            + field[y1, x1] * wx * wy
        )

    def distance_at(self, point) -> float:
        """Signed distance to the nearest wall at an arbitrary world point."""
        return self._sample(self.sdf, point)

    def gradient_at(self, point) -> np.ndarray:
        """Gradient of the SDF: unit-ish direction away from the nearest wall."""
        return np.array(
            [self._sample(self._grad_x, point), self._sample(self._grad_y, point)]
        )

    def blocked(self, clearance: float = 0.0) -> np.ndarray:
        """Cached bool grid of cells closer than ``clearance`` to a wall."""
        key = float(clearance)
        grid = self._inflated.get(key)
        if grid is None:
            grid = self.sdf < key
            self._inflated[key] = grid
        return grid

    def nearest_free_cell(self, rc, clearance: float = 0.0):
        """Closest unblocked cell to ``(row, col)``."""
        free = np.argwhere(~self.blocked(clearance))
        if len(free) == 0:
            raise ValueError("no free cells in the environment")
        closest = free[np.argmin(np.linalg.norm(free - np.asarray(rc), axis=1))]
        return int(closest[0]), int(closest[1])

    def free_spawn(self) -> np.ndarray:
        """Centre of the free cell closest to the middle of the map."""
        free = np.argwhere(~self.blocked(0.0))
        if len(free) == 0:
            raise ValueError("map has no free cells")
        mid = np.asarray(self.shape) / 2
        r, c = free[np.argmin(np.linalg.norm(free + 0.5 - mid, axis=1))]
        return self.cell_center_world(r, c)

    def ray_clearance(
        self, point, angle: float, max_range: float, clearance: float = 0.0
    ) -> float:
        """Cheap SDF-based ray distance: first sample within ``clearance``."""
        direction = np.array([np.cos(angle), np.sin(angle)])
        step = max(self.cell / 2, 1e-6)
        for s in np.arange(step, max_range + step, step):
            if self.distance_at(np.asarray(point) + direction * s) < clearance:
                return float(s)
        return float(max_range)
