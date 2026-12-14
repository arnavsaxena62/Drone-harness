# DroneSim — Agent Context / Handoff

This file is a complete context dump for anyone (human or AI) picking up the
project. It describes what the code does, how it is organised, the conventions
and invariants that matter, past decisions, and known gotchas. The source of
truth is the code itself; this document is a map, not a specification.

---

## 1. What the project is

A small 2D drone simulator. A binary image (`map.png`, white = wall) is loaded
into an `Environment`. Two navigation strategies exist:

- **`AStarAgent`** — plans a grid path with A* over a distance-field-inflated
  occupancy grid, then follows the waypoints with corner-aware braking.
- **`Wanderer`** — reactive agent that blends batched sensor rays with the
  signed distance field gradient for wall avoidance.

`Agent.step()` performs physics integration, jerk/accel limiting, collision
checking, and heading updates. OpenCV renders the resulting route.

---

## 2. Quick start

```bash
uv sync                       # install (project is packaged, tool.uv.package = true)
uv run pytest                 # 26 tests
uv run python main.py         # writes path.png
uv run dronesim               # installed console script, same as main.py

uv run python -m examples.inspect_env
uv run python -m examples.run_astar
uv run python -m examples.show_route     # writes route_preview.png
```

Python >= 3.11. Dependencies: numpy, opencv-python. Dev: pytest.

---

## 3. Repository state

- Remote: `https://github.com/arnavsaxena62/Drone-harness.git`
- Branch: `master`, upstream `origin/master`
- Working tree: clean (all work committed)
- Recent commits:
  - `e3e42d2` tests and env refactoring and directory cleanup (current HEAD)
  - `1df0c94` astar agent and goal
  - `d932ec1` visualisation
  - `5062c83` base class working
  - `d8e3613` agent raycasting and collision

---

## 4. File map

```
main.py                  thin launcher -> src.main.main()
map.png                  5x5 binary map (white = wall)
path.png                generated output of the main simulation
pyproject.toml           project metadata, script entry point, pytest config
uv.lock                  locked dependencies

src/
  __init__.py
  main.py                main(): builds Environment + AStarAgent, runs sim, writes path.png
  env.py                 Environment class + raster/geometry helpers (core of the project)
  astar.py               a_star() + AStarAgent
  wanderer.py            Wanderer reactive agent
  display_route.py       render_route(), show_route() (OpenCV)
  agent/
    __init__.py          re-exports Agent, CollisionException, rotate
    core.py              Agent base class: physics, collision, ray casting

examples/
  inspect_env.py         prints environment layers and scaling demo
  run_astar.py           plans and follows a route
  show_route.py          headless-safe render demo

tests/
  test_env.py            SDF, occupancy, coordinates, constructors
  test_scaling.py        scale() / resample() behaviour
  test_agent.py          collision, bounds, rays, scan, stepping
  test_astar.py          planning, snapping, no-route, agent goal reaching
  test_wanderer.py       goal reaching in open space
```

---

## 5. Core architecture

### 5.1 `Environment` (`src/env.py`)

Single source of truth. Owns `occupancy` (bool `(rows, cols)`, True = wall),
`cell`, `origin`, `image_path`, `border`, `walls` (`(S, 2, 2)` segments), `sdf`,
gradients, and a cache of inflated grids.

Constructors:
- `Environment.from_image(path, cell=100, border=True, wall_is_white=True)`
- `Environment.from_occupancy(occ, cell=1, border=False, origin, image_path)`
- `Environment.from_walls(walls, bounds, cell=100, clearance=0, image_path)` —
  rasterizes geometry; see gotcha 6.1.

Derived layers (built once in `_build_layers`):
- `sdf`: signed distance to nearest wall, world units, **positive in free
  space, negative inside walls**. Computed with two `cv2.distanceTransform`
  calls (free mask and wall mask), a half-cell correction (`df - 0.5`) so a
  cell centre's value matches the geometric distance to the wall on the cell
  boundary, then multiplied by `cell`. Values are capped at `max(shape)` to
  avoid OpenCV's `FLT_MAX` for masks with no foreground.
- gradients via `np.gradient(sdf, cell)`; zero arrays for degenerate 1-D shapes.

Queries:
- `blocked(clearance)` → cached `sdf < clearance` bool grid.
- `distance_at(point)` → bilinear SDF sample at an arbitrary world point.
- `gradient_at(point)` → bilinear sample of the SDF gradient.
- `nearest_free_cell(rc, clearance)`, `free_spawn()`, `ray_clearance(...)`.

Coordinates: `world_to_cell(point, clip=True)`, `cell_center_world(row, col)`,
`world_to_px`, `worlds_to_px`. `bounds` is derived from origin, shape and cell.

Transformations (both **pure**, returning a new instance):
- `scale(factor, *, pivot=None)` — multiplies cell, bounds, wall coordinates
  and SDF by `factor`; reuses gradients (scale-invariant); clears the cache.
  Uses private `_from_layers` factory. Pivot defaults to world origin.
- `resample(cell=..., *, factor=...)` — changes grid resolution over the same
  world extent. Downsampling is conservative (any covered wall ⇒ new wall);
  upsampling is nearest-neighbour. Recomputes all derived layers.

### 5.2 Coordinate systems (critical)

- **Grid**: `(row, col)` = `(y, x)`. Cell centre = `origin + (index + 0.5) * cell`.
- **World units**: `cell` defaults to 100. All agent parameters are in world
  units.
- **Pixels**: `world_to_px(point, px_per_cell)` converts world → display pixels.

All `+0.5` handling lives in `Environment`; do not repeat it in callers.

### 5.3 `Agent` (`src/agent/core.py`)

Constructor: `radius`, `max_accel`, `max_jerk`, `bounds`, `goal`.
`step(env, dt=0.05)` calls `algorithm(env)`, clamps jerk and acceleration,
integrates semi-implicitly, checks `_collides`, then updates velocity/position
and `facing`.

Collision (`_collides`): bounds check → exact segment-intersection test on the
move centreline (catches tunneling) → SDF samples along the move (up to 8,
radius clearance). Raises `CollisionException(start, end)`.

Sensors: `ray(env, angle, max_range)` and `scan(env, n_rays, fov, max_range)`.
`_rays` computes all rays at once as a `(rays, segments)` vectorized
intersection; angles are relative to `self.facing`.

### 5.4 A* (`src/astar.py`)

`a_star(env, start, goal, clearance=0, allow_diagonal=True)`:
- grid = `env.blocked(clearance)` (cached)
- start/goal snapped with `env.nearest_free_cell`
- 8-connected moves, octile heuristic, diagonal corner-cutting forbidden
- heap stores `(f, tie, g, node)`; stale entries skipped via `g > cost_so_far[current]`
- returns world-coordinate waypoints from `env.cell_center_world`

`AStarAgent(env, clearance=0, radius=0.15, cruise_speed=None,
waypoint_tol=None, **kwargs)`:
- `clearance` inflates walls for planning; `radius` is the physical collision
  radius passed to `Agent` — **independent** (this was a past bug).
- replans on goal change or when knocked >2 cells off course
- `_wanted_speed`/`_corner_speed` implement braking into turns; final waypoint
  is a full stop.

### 5.5 `Wanderer` (`src/wanderer.py`)

`Wanderer(cell=1, n_rays=16, **kwargs)`. Ray angles and direction table are
precomputed in `__init__`. `algorithm(env)` blends:
- repulsion from batched `scan()` distances, rotated from facing frame to world
- SDF gradient push, weighted by closeness to walls
- goal attraction, with speed eased on approach

### 5.6 Display (`src/display_route.py`)

`render_route(path, image_path, cell, px_per_cell, line_color, goal, env)` and
`show_route(...)`. If `env` is passed, the background is built directly from
`env.occupancy` (wall cells white, free cells black) at one pixel per cell,
then scaled by `px_per_cell` with `INTER_NEAREST`, so the image always matches
the map the agent planned on — even when the environment came from
`from_occupancy` with no `image_path`. Without `env`, `image_path` is read as a
grayscale background instead. Path polyline, start/end dots, per-waypoint dots,
and an optional cyan goal crosshair (BGR `(255, 255, 0)`) are drawn.

---

## 6. Conventions, invariants, gotchas

1. **Start/goal must be free cell centres.** The current `map.png` has wall
   cells at e.g. `(150, 350)` and `(450, 450)`. Old demos used those and only
   worked because collision was permissive; with the SDF they immediately
   collide. Valid demo points: `env.cell_center_world(2, 0)` = `[50, 250]` and
   `env.cell_center_world(2, 4)` = `[450, 250]`.

2. **`from_walls` is geometry-rasterization, and the even-odd test is fragile.**
   `_inside_wall_mask` adds a boundary box internally; wall sets produced by
   `grid_to_segments(..., border=True)` already contain partial boundary
   segments, and the combination reconstructs the original grid. Borderless
   wall sets can invert the mask. Prefer `from_image`/`from_occupancy` for new
   work; treat `from_walls` as a legacy geometry-first constructor.

3. **SDF is resolution-limited.** Quantization is roughly ±cell/2; collision
   uses bilinear sampling and an exact segment narrow phase to compensate.
   Do not expect SDF-derived grids to be bit-identical to ray-cast grids.

4. **`clearance` ≠ `radius`.** Never reuse one variable for both.

5. **Scaling does not rescale agents.** After `env.scale(f)` or
   `env.resample(...)`, world-unit agent parameters (`radius`, `cruise_speed`,
   `waypoint_tol`, `sense_range`) still refer to the old units. Rescale them
   manually if behaviour must be preserved.

6. **Resampling may shift the extent by <1 cell** because new dimensions are
   rounded; origin is kept fixed.

7. **Imports.** Tests rely on `pythonpath = ["."]` in `pyproject.toml`. The old
   `sys.path.insert(...)` hacks were removed. Run scripts as modules from the
   repo root (`python -m examples....`) or use `main.py`.

8. **Headless OpenCV.** Demos do not call `cv2.imshow`; `show_route()` (the
   interactive helper) still does, so avoid it in headless environments.

9. **Generated files:** `path.png` is tracked (regenerated by `main.py`);
   `route_preview.png`, `.pytest_cache/`, `dronesim.egg-info/` are ignored.

---

## 7. Testing

`uv run pytest -q` — 26 tests. Coverage:
- `test_env.py` — SDF sign, blocked/occupancy equivalence, cache stability,
  coordinate round-trips, bounds, spawn, constructors.
- `test_scaling.py` — geometry scaling, query consistency, round-trip, pivot,
  bad factors, conservative downsampling, resample args.
- `test_agent.py` — wall crossing, bounds, ray distances, scan/ray agreement,
  empty environment, free stepping.
- `test_astar.py` — free/adjacent waypoints, goal snapping, no-route case,
  agent clearance independence, goal reaching.
- `test_wanderer.py` — reaches a goal in open space.

When changing core behaviour, add or update a test in the matching file first.

---

## 8. History / major decisions

- `d8e3613`–`d932ec1`: initial base agent, raycasting/collision, environment,
  visualisation.
- `1df0c94` ("astar agent and goal"): added A* agent; kept the old
  image → segments → grid pipeline.
- `e3e42d2` (current): consolidated the environment into `Environment` with an
  SDF, hybrid collision, vectorized rays, fixed the `clearance`/`radius`
  conflation, removed stale A* heap entries, added tests, moved demos to
  `examples/`, renamed `classFile.py` → `core.py`, deleted `image_utils.py`,
  removed legacy wrappers, and made the project installable with a
  `dronesim` console script.
- Deliberate decision: **skip** renaming the `src` package to `dronesim` (was
  offered as optional cleanup; imports use `from src...`).

---

## 9. Known limitations / possible future work

- Vectorize `grid_to_segments` (currently Python loops over rows/columns).
- Add an agent helper that rescales world-unit parameters alongside
  `env.scale()` / `env.resample()`.
- Improve `from_walls` rasterization (flood-fill or sub-cell sampling) so it is
  robust for borderless geometry.
- Add continuous visualization / animation during the simulation loop.
- Rename package `src` → `dronesim` to remove the generic name and the
  `pythonpath` workaround.
- Add CI config and coverage reporting.

---

## 10. Where to start for common tasks

- **Change map semantics / loading** → `src/env.py` (`load_occupancy`,
  `from_image`, `_build_layers`).
- **Change pathfinding** → `src/astar.py` (`a_star`, `AStarAgent.plan`).
- **Change motion/collision** → `src/agent/core.py` (`step`, `_collides`).
- **Change reactive behaviour** → `src/wanderer.py`.
- **Change visuals** → `src/display_route.py`.
- **Add a demo** → `examples/`, run with `python -m examples.<name>`.
- **Add a test** → matching file under `tests/`.

Always finish with `uv run pytest -q` and a smoke run of `uv run python main.py`.
