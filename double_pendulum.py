"""
Python Shows the Butterfly Effect in 30 Seconds
Code Crunch (@codecrunch98)

Simulates three double pendulums (a pendulum with a second pendulum hanging from its end)
that start almost exactly the same: the second one differs by a millionth of a degree, and the
third by two millionths. At first they swing together, then they drift onto completely
different paths. This is chaos, also called the butterfly effect. The motion is computed from
the double pendulum equations, and the trails are drawn with braille characters in red, green
and blue, which overlap to make white while they stay together.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 40x23 characters. True colour is needed.

How to run:
  python3 double_pendulum.py
  The run lasts 1,500 frames (about 50 seconds). Press Ctrl+C to stop early.
"""

import math, time

COLS, ROWS = 40, 22                     # terminal characters
W, H = COLS * 2, ROWS * 4               # braille dots: 2 x 4 per character
G = 9.81                                # gravity; rods are 1 m, bobs 1 kg
SCALE, PX, PY = 19, W // 2, 40          # dots per metre, pivot position
COLOURS = [(255, 60, 60), (60, 255, 90), (70, 140, 255)]   # red green blue
TINY = math.radians(0.000001)           # a millionth of a degree

pends = [{"a1": 2.0, "a2": 2.0 + k * TINY,     # k = 0, 1, 2
          "w1": 0.0, "w2": 0.0, "trail": []} for k in range(3)]

def accel(a1, a2, w1, w2):              # double pendulum equations of motion
    d = a1 - a2
    den = 3 - math.cos(2 * d)
    al1 = (-3 * G * math.sin(a1) - G * math.sin(a1 - 2 * a2)
           - 2 * math.sin(d) * (w2 * w2 + w1 * w1 * math.cos(d))) / den
    al2 = 2 * math.sin(d) * (2 * w1 * w1 + 2 * G * math.cos(a1)
                             + w2 * w2 * math.cos(d)) / den
    return al1, al2

def step(p, dt=1 / 30 / 50):    # 50 tiny steps per frame
    for _ in range(50):
        al1, al2 = accel(p["a1"], p["a2"], p["w1"], p["w2"])
        p["w1"] += al1 * dt
        p["w2"] += al2 * dt
        p["a1"] += p["w1"] * dt
        p["a2"] += p["w2"] * dt

def frame(t):
    canvas = {}                          # (x, y) -> [r, g, b], colours add up

    def dot(x, y, c, a=1.0):
        x, y = round(x), round(y)
        if 0 <= x < W and 0 <= y < H:
            px = canvas.setdefault((x, y), [0, 0, 0])
            for i in range(3):
                px[i] = max(px[i], min(255, int(c[i] * a)))

    def line(x0, y0, x1, y1, c, a=1.0):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            dot(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, c, a)

    layers = []
    for p, c in zip(pends, COLOURS):
        x1 = PX + SCALE * math.sin(p["a1"]); y1 = PY + SCALE * math.cos(p["a1"])
        x2 = x1 + SCALE * math.sin(p["a2"]); y2 = y1 + SCALE * math.cos(p["a2"])
        p["trail"] = (p["trail"] + [(x2, y2)])[-45:]
        layer = {}
        canvas = layer
        tr = p["trail"]
        for i in range(1, len(tr)):
            line(*tr[i - 1], *tr[i], c, 0.15 + 0.5 * i / len(tr))
        line(PX, PY, x1, y1, c); line(x1, y1, x2, y2, c)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                dot(x1 + dx, y1 + dy, c); dot(x2 + dx, y2 + dy, c)
        layers.append(layer)
    canvas = {}
    for layer in layers:                 # red + green + blue = white
        for k, (r, g, b) in layer.items():
            px = canvas.setdefault(k, [0, 0, 0])
            px[0] = min(255, px[0] + r); px[1] = min(255, px[1] + g); px[2] = min(255, px[2] + b)
    dot(PX, PY, (255, 255, 255))
    rows = []
    for cy in range(ROWS):
        row = ""
        for cx in range(COLS):
            bits, col = 0, [0, 0, 0]
            for i, (dx, dy) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0),
                                          (1, 1), (1, 2), (0, 3), (1, 3)]):
                px = canvas.get((cx * 2 + dx, cy * 4 + dy))
                if px:
                    bits |= 1 << i
                    col = [max(a, b) for a, b in zip(col, px)]
            row += (f"\x1b[38;2;{col[0]};{col[1]};{col[2]}m{chr(0x2800 + bits)}"
                    if bits else " ")
        rows.append(row + "\x1b[0m")
    gap = math.degrees(abs(pends[1]["a2"] - pends[0]["a2"]))   # red vs green
    rows.append(f"\x1b[38;5;245m t = {t:4.1f} s   gap = {gap:.7f} deg\x1b[0m")
    return "\n".join(rows)

if __name__ == "__main__":
    for n in range(1500):
        print("\x1b[H\x1b[2J" + frame(n / 30), flush=True)
        for p in pends:
            step(p)
        time.sleep(1 / 30)
