import cv2
import numpy as np


def load_occupancy(path: str, wall_is_white: bool = True) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {path}")
    # threshold so antialiased grays do not create junk cells
    occ = img > 127 if wall_is_white else img <= 127
    return occ


def _runs(mask: np.ndarray):
    """start and end (exclusive) index of each run of True in a 1D bool array"""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def grid_to_segments(occ: np.ndarray, cell: float = 1.0, border: bool = False) -> np.ndarray:
    """
    occ: (rows, cols) bool, True = obstacle
    returns (N, 2, 2) float array of segments [[x0, y0], [x1, y1]]
    x = column, y = row, both scaled by cell
    border=True also adds walls around the image edge
    """
    rows, cols = occ.shape
    p = np.pad(occ, 1, constant_values=border)

    # horizontal edges: between row k-1 and row k, at y = k, one per column
    h = p[:-1, 1:-1] != p[1:, 1:-1]          # (rows + 1, cols)
    # vertical edges: between col k-1 and col k, at x = k, one per row
    v = p[1:-1, :-1] != p[1:-1, 1:]          # (rows, cols + 1)

    segs = []
    for k in range(rows + 1):
        for a, b in zip(*_runs(h[k])):
            segs.append([[a, k], [b, k]])
    for k in range(cols + 1):
        for a, b in zip(*_runs(v[:, k])):
            segs.append([[k, a], [k, b]])

    if not segs:
        return np.zeros((0, 2, 2))
    return np.array(segs, dtype=float) * cell


def render_segments(segs: np.ndarray, world_size, px_per_unit: float = 0.2) -> np.ndarray:
    """
    segs: (N, 2, 2) in world units
    world_size: (width, height) in world units
    """
    w, h = world_size
    canvas = np.zeros((int(h * px_per_unit) + 1, int(w * px_per_unit) + 1, 3), np.uint8)
    for (x0, y0), (x1, y1) in segs * px_per_unit:
        cv2.line(canvas, (round(x0), round(y0)), (round(x1), round(y1)), (255, 255, 255), 2)
    return canvas

def ImageToEnv(imageurl, cell=100.0, border=True, wall_is_white=True):
    occ = load_occupancy(imageurl, wall_is_white=wall_is_white)
    segs = grid_to_segments(occ, cell=cell, border=border)
    return occ, segs


def free_spawn(occ, cell=100.0):
    """center of the free cell closest to the middle of the map, in world units"""
    free = np.argwhere(~occ)                       # (row, col)
    if len(free) == 0:
        raise ValueError("map has no free cells")
    mid = np.array(occ.shape) / 2
    r, c = free[np.argmin(np.linalg.norm(free + 0.5 - mid, axis=1))]
    return np.array([c + 0.5, r + 0.5]) * cell     # x = col, y = row

if __name__ == "__main__":
    CELL = 100.0
    occ = load_occupancy("./map.png", wall_is_white=True)
    print("wall fraction:", occ.mean(), "unique:", np.unique(occ))

    segs = grid_to_segments(occ, cell=CELL, border=True)
    print("segments:", segs.shape)

    rows, cols = occ.shape
    canvas = render_segments(segs, (cols * CELL, rows * CELL), px_per_unit=20 / CELL)
    cv2.imshow("Walls", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()