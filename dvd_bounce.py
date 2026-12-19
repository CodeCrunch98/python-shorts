"""
Will It Hit the Corner? Bouncing Logo in Python
Code Crunch (@codecrunch98)

Bounces a small 'DVD' logo around a box in the terminal, like the classic DVD screensaver.
The logo moves diagonally and reverses direction when it hits a wall, changing colour on every
bounce. It counts the bounces and the corner hits, which happen when it hits a side wall and
the top or bottom wall on the same step.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 40x21 characters. Colour support is needed.

How to run:
  python3 dvd_bounce.py
  The run lasts 560 frames (about 34 seconds). Press Ctrl+C to stop early.
"""

import time

W, H = 40, 20
LOGO = ["+-------+",
        "| D V D |",
        "+-------+"]
LW, LH = len(LOGO[0]), len(LOGO)
COLORS = ["\x1b[91m", "\x1b[92m", "\x1b[93m", "\x1b[94m", "\x1b[95m", "\x1b[96m"]
x, y, dx, dy, hits, corners, color = 5, 7, 1, 1, 0, 0, 0

for frame in range(560):
    x += dx
    y += dy
    hit_x = x <= 1 or x + LW >= W - 1
    hit_y = y <= 1 or y + LH >= H - 1
    if hit_x:
        dx = -dx
    if hit_y:
        dy = -dy
    if hit_x or hit_y:
        hits += 1
        color = (color + 1) % len(COLORS)
    if hit_x and hit_y:
        corners += 1
    screen = [[" "] * W for _ in range(H)]
    for i in range(W):
        screen[0][i] = screen[H - 1][i] = "-"
    for j in range(H):
        screen[j][0] = screen[j][W - 1] = "|"
    for j, row in enumerate(LOGO):
        for i, ch in enumerate(row):
            screen[y + j][x + i] = ch
    print("\x1b[H\x1b[2J" + COLORS[color] + "\n".join("".join(r) for r in screen)
          + f"\x1b[0m\nbounces: {hits}   corner hits: {corners}", flush=True)
    time.sleep(0.06)
