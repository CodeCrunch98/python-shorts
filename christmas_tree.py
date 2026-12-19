"""
I Made a Christmas Tree in Python
Code Crunch (@codecrunch98)

Draws an animated Christmas tree made of text in the terminal. The tree is built from rows of
'^' characters with a star on top and a trunk, and coloured 'o' lights chase across it. Snow
flakes fall and drift in the background, and a 'MERRY CHRISTMAS' message flashes at the bottom.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 31x22 characters. Colour support is needed.

How to run:
  python3 christmas_tree.py
  The run lasts 300 frames (about 30 seconds). Press Ctrl+C to stop early.
"""

import random, time

W, H = 31, 22
random.seed(25)
snow = [(random.randrange(W), random.randrange(H)) for _ in range(45)]
G, R, Y, C, Wh, X = "\x1b[92m", "\x1b[91m", "\x1b[93m", "\x1b[96m", "\x1b[97m", "\x1b[0m"

def frame(n):
    grid = [[" "] * W for _ in range(H)]
    for x, y in snow:  # snow falls one row every 2 frames and drifts
        grid[(y + n // 2) % H][(x + (n // 8) % 3 - 1) % W] = Wh + "."
    grid[1][W // 2] = Y + "*"  # the star
    for row in range(1, 16):  # the tree
        for x in range(W // 2 - row + 1, W // 2 + row):
            bulb = (x * 3 + row * row + n // 3) % 5 == 0
            color = [R, Y, C][(x + row) % 3]
            grid[row + 1][x] = color + "o" if bulb else G + "^"
    for row in (17, 18):
        grid[row][W // 2 - 1:W // 2 + 2] = [Y + "|"] * 3  # the trunk
    grid[19] = [Wh + "~"] * W  # snowy ground
    msg = " MERRY  CHRISTMAS "
    for i, ch in enumerate(msg):
        grid[21][(W - len(msg)) // 2 + i] = [R, G][(i + n // 5) % 2] + ch
    return "\n".join("".join(r) for r in grid) + X

if __name__ == "__main__":
    for n in range(300):
        print("\x1b[H\x1b[2J" + frame(n), flush=True)
        time.sleep(0.1)
