"""
I Ran Langton's Ant for 11,000 Steps in Python
Code Crunch (@codecrunch98)

Simulates Langton's Ant, a tiny 'ant' that walks on a grid of cells and follows just two rules:
on a dark cell it turns right, on a coloured cell it turns left, and it flips the cell either way.
The drawing starts out symmetric, turns into chaos, and after about 10,000 steps the ant
suddenly builds a repeating diagonal 'highway'. Cells are coloured by the step when they were
flipped, and the grid is drawn in the terminal with half-block characters and true colour.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 80x33 characters. True colour is needed for the colours.

How to run:
  python3 langtons_ant.py
  The run lasts about 1,140 frames (around 38 seconds). Press Ctrl+C to stop early.
"""

import sys, time

W, H = 80, 64                           # grid pixels (80 cols x 32 half-block rows)
x, y, d = 50, 23, 0                     # start offset so highway runs cleanly to bottom-left
dx, dy = (0, 1, 0, -1), (-1, 0, 1, 0)   # N, E, S, W
grid = {}                               # (x, y) -> step when flipped on
step = 0

def color(s):
    if not s: return (10, 12, 18)
    if s < 600: return (60, 210, 255)       # early symmetry: cyan
    if s < 10000:                           # chaos phase: warm amber/gold
        t = (s - 600) / 9400
        return (255, int(195 - 95 * t), int(55 + 40 * t))
    return (255, 70, 185)                   # highway phase: neon magenta

def render():
    out = ["\x1b[H\x1b[2J"]
    for row in range(0, H, 2):
        line = []
        for col in range(W):
            top = (255, 255, 255) if (col == x and row == y) else color(grid.get((col, row), 0))
            bot = (255, 255, 255) if (col == x and row + 1 == y) else color(grid.get((col, row + 1), 0))
            line.append(f"\x1b[38;2;{top[0]};{top[1]};{top[2]};48;2;{bot[0]};{bot[1]};{bot[2]}m\u2580")
        out.append("".join(line) + "\x1b[0m\n")
    phase = "SYMMETRY" if step < 500 else ("CHAOS" if step < 10000 else "HIGHWAY!")
    out.append(f"\x1b[38;2;255;214;90m step {step:5d}   cells {len(grid):4d}   phase: {phase:<10}\x1b[0m\n")
    sys.stdout.write("".join(out)); sys.stdout.flush()

def speed(f):
    if f < 90: return 3
    if f < 165: return 4
    if f < 360: return 6
    if f < 510: return 24
    if f < 660: return 32
    if f < 900: return 5
    return 2

for frame in range(1140):
    for _ in range(speed(frame)):
        if (x, y) in grid:
            del grid[(x, y)]            # colored cell: flip off, turn left
            d = (d - 1) % 4
        else:
            grid[(x, y)] = step + 1     # dark cell: flip on, turn right
            d = (d + 1) % 4
        x = (x + dx[d]) % W
        y = (y + dy[d]) % H
        step += 1
    render()
    time.sleep(1 / 30)
