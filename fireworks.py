"""
I Coded Fireworks in Python (One Is a Heart ❤️)
Code Crunch (@codecrunch98)

Launches fireworks in the terminal. Rockets fly up and slow down under gravity, then burst at
the top of their climb into sparks that spread out, slow down with air drag, fall and fade.
About one rocket in four bursts into a heart shape instead of a circle, using the classic
heart curve. Sparks are drawn with characters that fade from '@' to '.', in 256 terminal colours.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 36x30 characters. 256-colour support is needed.

How to run:
  python3 fireworks.py
  The run lasts 900 frames (about 45 seconds). Press Ctrl+C to stop early.
"""

import math, random, time
W, H = 36, 30
COLOURS = [196, 208, 226, 46, 51, 201, 231]       # red orange yellow green cyan pink white
FADE = "@*+:. "                                    # bright -> gone
rockets, sparks = [], []

def launch():
    rockets.append({"x": random.uniform(6, W - 6), "y": H - 1.0,
                    "vy": -random.uniform(1.1, 1.4), "c": random.choice(COLOURS),
                    "heart": random.random() < 0.25})

def explode(r):
    n = 60
    for k in range(n):
        t = 2 * math.pi * k / n
        if r["heart"]:                              # heart curve
            dx = 16 * math.sin(t) ** 3 / 16
            dy = -(13 * math.cos(t) - 5 * math.cos(2 * t)
                   - 2 * math.cos(3 * t) - math.cos(4 * t)) / 16
            sp = 1.0
        else:                                       # round burst
            dx, dy, sp = math.cos(t), math.sin(t), random.uniform(0.6, 1.2)
        sparks.append({"x": r["x"], "y": r["y"], "vx": dx * sp * 1.2,
                       "vy": dy * sp * 0.6, "life": 1.0, "c": r["c"]})

def step():
    if random.random() < 0.12:
        launch()
    for r in rockets[:]:
        r["y"] += r["vy"]
        r["vy"] += 0.05                             # gravity slows it down
        if r["vy"] > -0.15:                         # top of the climb: boom
            rockets.remove(r)
            explode(r)
    for s in sparks[:]:
        s["x"] += s["vx"]; s["y"] += s["vy"]
        s["vx"] *= 0.85                             # air drag
        s["vy"] = s["vy"] * 0.85 + 0.03             # drag + gravity
        s["life"] -= 0.035
        if s["life"] <= 0 or not (0 <= s["x"] < W and 0 <= s["y"] < H):
            sparks.remove(s)

def frame():
    grid = [[" "] * W for _ in range(H)]
    for s in sparks:
        ch = FADE[int((1 - s["life"]) * (len(FADE) - 1))]
        grid[int(s["y"])][int(s["x"])] = f"\x1b[38;5;{s['c']}m{ch}"
    for r in rockets:
        grid[int(r["y"])][int(r["x"])] = "\x1b[38;5;230m|"
    return "\n".join("".join(row) + "\x1b[0m" for row in grid)

if __name__ == "__main__":
    for n in range(900):
        step()
        print("\x1b[H\x1b[2J" + frame(), flush=True)
        time.sleep(0.05)
