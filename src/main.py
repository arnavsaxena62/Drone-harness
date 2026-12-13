import numpy as np

from agent import Agent
from env import ImageToEnv, free_spawn

CELL = 100.0
occ, walls = ImageToEnv("./map.png", cell=CELL)

agent = Agent()
agent.position = free_spawn(occ, CELL)

print("position:", agent.position)
print(agent.scan(walls=walls, n_rays=16, max_range=10 * CELL))
