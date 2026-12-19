"""
I Made Conway's Game of Life in Python
Code Crunch (@codecrunch98)

Runs Conway's Game of Life, a cellular automaton where simple rules make patterns that seem
alive. Each generation, a live cell with 2 or 3 live neighbours survives, a dead cell with
exactly 3 live neighbours becomes alive, and every other cell dies or stays dead. The grid
starts with a glider gun, which shoots a new glider every 30 generations, and the edges wrap
around so gliders come back from the other side. Live cells are shown as green '#' characters.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 38x25 characters. Colour support is needed.

How to run:
  python3 game_of_life.py
  The run lasts 200 generations (about 16 seconds). Press Ctrl+C to stop early.
"""

import time
W, H = 38, 24
grid = [[0] * W for _ in range(H)]
# glider gun: shoots a new glider every 30 generations
gun = [
    "........................O...........",
    "......................O.O...........",
    "............OO......OO............OO",
    "...........O...O....OO............OO",
    "OO........O.....O...OO..............",
    "OO........O...O.OO....O.O...........",
    "..........O.....O.......O...........",
    "...........O...O....................",
    "............OO......................",
]
for y, row in enumerate(gun):
    for x, ch in enumerate(row):
        grid[y + 1][x] = ch == "O"
def neighbours(g, x, y):
    return sum(g[(y + dy) % H][(x + dx) % W]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)
               if (dx, dy) != (0, 0))
def step(g):
    new = [[0] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            n = neighbours(g, x, y)
            # born with 3 neighbours, survives with 2 or 3
            new[y][x] = n == 3 or (g[y][x] and n == 2)
    return new
for gen in range(200):
    alive = sum(map(sum, grid))
    print("\x1b[H\x1b[2J" + f"Generation {gen:3}   alive {alive:3}")
    for row in grid:
        print("".join("\x1b[92m#" if c else "\x1b[90m." for c in row)
              + "\x1b[0m")
    grid = step(grid)
    time.sleep(0.08)
