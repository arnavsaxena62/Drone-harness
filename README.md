# DroneSim

![Example route planned through the map by the A* agent](path.png)

A small 2D drone simulator with grid-based A* planning and a reactive sensor
agent. Maps are binary images (white = wall), loaded into an `Environment`
that owns the grid, wall geometry, signed distance field, and coordinate
transforms.

## Install

```bash
uv sync
```

## Run

```bash
uv run python main.py          # or: uv run dronesim
uv run python -m src.main      # saves the agent's route to path.png
```

Other demos:

```bash
uv run python -m examples.inspect_env   # inspect environment layers and scaling
uv run python -m examples.run_astar     # plan and follow a route
uv run python -m examples.show_route    # write route_preview.png
```

## Tests

```bash
uv run pytest
```

## Architecture

- **`src/env.py`** — `Environment` is the single source of truth. It caches
  the wall segments, signed distance field (SDF, positive in free space), its
  gradients, and inflated occupancy grids. It also owns all coordinate
  conversions (`world_to_cell`, `cell_center_world`, `world_to_px`).
- **`src/agent/core.py`** — physics, collision (SDF broad phase plus
  exact segment narrow phase), and vectorized ray casting.
- **`src/astar.py`** — A* over `env.blocked(clearance)` plus `AStarAgent`,
  which follows waypoints with corner-aware braking.
- **`src/wanderer.py`** — reactive agent mixing batched sensor rays with the
  SDF gradient for smooth wall avoidance.
- **`src/display_route.py`** — OpenCV visualisation.

## Coordinate systems

- **Grid:** `(row, col)`, with `row` = y axis and `col` = x axis.
- **World units:** a cell centre is at `origin + (index + 0.5) * cell`; `cell`
  defaults to 100. The `+0.5` is handled by `Environment`.
- **Pixels:** `world_to_px` / `worlds_to_px` convert world units to display
  pixels using `px_per_cell`.

## Scaling the environment

`Environment` provides two pure transformations, both returning a **new**
instance (the original is never mutated):

- **`env.scale(factor, pivot=(0, 0))`** scales world geometry while keeping the
  grid topology. `cell`, bounds, wall coordinates and SDF values are multiplied
  by `factor`; gradients are reused because they are scale-invariant. Use this
  to zoom a world in or out cheaply.
- **`env.resample(cell=...)`** (or `factor=...`) changes the grid resolution over
  the same world extent. Downsampling is conservative: a new cell is blocked if
  any old cell it covers is blocked, so thin walls cannot vanish. Walls, SDF and
  gradients are recomputed for the new grid.

Note that agent parameters in world units (`radius`, `cruise_speed`,
`waypoint_tol`, `sense_range`) are *not* scaled automatically — rescale them
alongside the environment when needed.

## `clearance` vs `radius`

`AStarAgent` takes two independent sizes:

- `clearance` inflates walls during planning (choose wide routes).
- `radius` is the physical collision radius passed to `Agent`.

Earlier versions used a single `radius` for both; they are now separate.

## Extending

To add a new navigation strategy, subclass `Agent`, implement
`algorithm(env)` to set `self.accel`, and pass an `Environment` to `step`.
