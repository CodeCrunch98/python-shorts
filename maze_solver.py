"""
This Maze Builds Itself, Then Solves Itself
Code Crunch (@codecrunch98)

Builds a random maze and then solves it, animated step by step in the terminal. The maze is
carved with a recursive backtracker: it walks forward, knocking down walls into unvisited
cells, and backs up at dead ends. Then a breadth-first search spreads out from the entrance,
marking every cell it checks, and finally the shortest path is traced back from the exit and
drawn in yellow.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 35x25 characters. 256-colour support is needed.

How to run:
  python3 maze_solver.py
  It ends on its own a few seconds after the maze is solved.
"""

import random, time
COLS, ROWS = 17, 12          # maze size in cells
W, H = COLS * 2 + 1, ROWS * 2 + 1
WALL = "\x1b[48;5;24m  \x1b[0m"          # blue wall
PATH = "  "                            # empty corridor
SEEN = "\x1b[38;5;244m\u2591\u2591\x1b[0m"   # checked cell
WAY = "\x1b[38;5;220m\u2588\u2588\x1b[0m"    # shortest route
grid = [[WALL] * W for _ in range(H)]

def show(delay):
    text = "\n".join("".join(r) for r in grid)
    print("\x1b[H\x1b[2J" + text, flush=True)
    time.sleep(delay)

def carve():                           # recursive backtracker
    stack = [(1, 1)]
    grid[1][1] = PATH
    while stack:
        x, y = stack[-1]
        options = []
        for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            nx, ny = x + dx, y + dy
            inside = 0 < nx < W - 1 and 0 < ny < H - 1
            if inside and grid[ny][nx] == WALL:
                options.append((nx, ny, dx, dy))
        if not options:                # dead end: back up
            stack.pop()
        else:
            nx, ny, dx, dy = random.choice(options)
            grid[y + dy // 2][x + dx // 2] = PATH
            grid[ny][nx] = PATH
            stack.append((nx, ny))
        show(0.03)

def solve():                           # breadth-first search
    grid[1][0] = PATH                  # entrance
    grid[H - 2][W - 1] = PATH          # exit
    start, goal = (1, 0), (W - 1, H - 2)
    prev, queue = {start: None}, [start]
    while queue:
        x, y = queue.pop(0)
        if (x, y) == goal:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            inside = 0 <= nx < W and 0 <= ny < H
            if (inside and grid[ny][nx] != WALL
                    and (nx, ny) not in prev):
                prev[(nx, ny)] = (x, y)
                queue.append((nx, ny))
                if (nx, ny) != goal:
                    grid[ny][nx] = SEEN
                show(0.02)
    p = goal                           # walk back from the exit
    while p:
        grid[p[1]][p[0]] = WAY
        p = prev[p]
        show(0.05)

if __name__ == "__main__":
    print("\x1b[2J", end="")
    carve()
    solve()
    time.sleep(3)
