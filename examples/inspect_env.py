"""Inspect the layers of the environment loaded from map.png."""

from pathlib import Path

from src.env import Environment

MAP = Path(__file__).resolve().parent.parent / "map.png"

if __name__ == "__main__":
    env = Environment.from_image(MAP, cell=100.0)
    print("shape:", env.shape, "walls:", len(env.walls))
    print("bounds:", env.bounds, "cell:", env.cell)
    print("sdf range:", float(env.sdf.min()), float(env.sdf.max()))
    print("spawn:", env.free_spawn())

    doubled = env.scale(2.0)
    print("scaled bounds:", doubled.bounds, "cell:", doubled.cell)
    coarse = env.resample(cell=200.0)
    print("resampled shape:", coarse.shape, "cell:", coarse.cell)
