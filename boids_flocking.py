"""
3 Simple Rules Make These Dots Flock in Python
Code Crunch (@codecrunch98)

Simulates a flock of 70 birds ('boids') that starts as random dots and slowly forms a flock.
Each bird follows three simple rules based on its neighbours: line up with their direction
(alignment), move toward their centre (cohesion), and steer away if too close (separation).
Partway through, a red hawk appears and the flock splits around it and rejoins. Each bird is
coloured by the direction it flies, drawn with braille characters and true colour.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 44x23 characters. True colour is needed.

How to run:
  python3 boids_flocking.py
  The run lasts 1,200 frames (about 40 seconds). Press Ctrl+C to stop early.
"""

import colorsys, math, random, time

COLS, ROWS = 44, 22                     # terminal characters
W, H = COLS * 2, ROWS * 4               # braille dots: 88 x 88 (edges wrap)
N, SPEED = 70, 0.9

birds = [{"x": random.uniform(0, W), "y": random.uniform(0, H),
          "a": random.uniform(0, 2 * math.pi), "tail": []} for _ in range(N)]
hawk = None                             # a predator joins later

def wrap(d, size):                      # shortest distance across the edge
    return (d + size / 2) % size - size / 2

def step():
    for b in birds:
        sx = sy = ax = ay = cx = cy = 0.0
        n = 0
        for o in birds:
            if o is b:
                continue
            dx, dy = wrap(o["x"] - b["x"], W), wrap(o["y"] - b["y"], H)
            d = math.hypot(dx, dy)
            if d < 12:
                n += 1
                ax += math.cos(o["a"]); ay += math.sin(o["a"])   # 1. align
                cx += dx; cy += dy                                # 2. stay close
                if d < 4:
                    sx -= dx / (d + 0.1); sy -= dy / (d + 0.1)    # 3. don't crash
        vx, vy = math.cos(b["a"]), math.sin(b["a"])
        if n:
            vx += 0.07 * ax / n + 0.012 * cx / n + 0.5 * sx
            vy += 0.07 * ay / n + 0.012 * cy / n + 0.5 * sy
        if hawk:                                                  # run from the hawk
            dx, dy = wrap(b["x"] - hawk["x"], W), wrap(b["y"] - hawk["y"], H)
            d = math.hypot(dx, dy)
            if d < 18:
                vx += 1.5 * dx / (d * d + 1); vy += 1.5 * dy / (d * d + 1)
        b["a"] = math.atan2(vy, vx)
    for b in birds:
        b["tail"] = (b["tail"] + [(b["x"], b["y"])])[-4:]
        b["x"] = (b["x"] + SPEED * math.cos(b["a"])) % W
        b["y"] = (b["y"] + SPEED * math.sin(b["a"])) % H
    if hawk:                                                      # hawk chases the nearest bird
        t = min(birds, key=lambda b: math.hypot(wrap(b["x"] - hawk["x"], W), wrap(b["y"] - hawk["y"], H)))
        dx, dy = wrap(t["x"] - hawk["x"], W), wrap(t["y"] - hawk["y"], H)
        d = math.hypot(dx, dy) + 0.01
        hawk["x"] = (hawk["x"] + 1.1 * dx / d) % W
        hawk["y"] = (hawk["y"] + 1.1 * dy / d) % H

def colour(a):                          # colour = the direction it flies
    r, g, b = colorsys.hsv_to_rgb((a / (2 * math.pi)) % 1, 0.75, 1)
    return int(r * 255), int(g * 255), int(b * 255)

def frame(n):
    dots = {}
    for b in birds:
        c = colour(b["a"])
        for x, y in b["tail"]:
            dots[(int(x), int(y))] = tuple(v // 2 for v in c)
        dots[(int(b["x"]), int(b["y"]))] = c
    if hawk:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                dots[(int(hawk["x"] + dx) % W, int(hawk["y"] + dy) % H)] = (255, 40, 40)
    rows = []
    for cy in range(ROWS):
        row = ""
        for cx in range(COLS):
            bits, col = 0, None
            for i, (dx, dy) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0),
                                          (1, 1), (1, 2), (0, 3), (1, 3)]):
                c = dots.get((cx * 2 + dx, cy * 4 + dy))
                if c:
                    bits |= 1 << i
                    col = c
            row += (f"\x1b[38;2;{col[0]};{col[1]};{col[2]}m{chr(0x2800 + bits)}"
                    if bits else " ")
        rows.append(row + "\x1b[0m")
    rows.append(f"\x1b[38;5;250m {N} birds | frame {n}{' | hawk!' if hawk else ''}\x1b[0m")
    return "\n".join(rows)

if __name__ == "__main__":
    for n in range(1200):
        if n == 660:
            hawk = {"x": 0.0, "y": 0.0}
        step()
        print("\x1b[H\x1b[2J" + frame(n), flush=True)
        time.sleep(1 / 30)
