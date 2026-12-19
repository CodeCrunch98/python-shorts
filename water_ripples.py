"""
Watch 2 Python Waves Cancel Each Other Out
Code Crunch (@codecrunch98)

Simulates waves in a small water tank, drawn in the terminal with half-block characters.
It starts with two wave sources moving together (in phase), then switches them to opposite
phases so the waves cancel each other along the middle, and ends with random raindrop
splashes. Under the hood it uses the 2D wave equation: each cell's next height comes from its
four neighbours and its previous height, with a little damping.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 64x33 characters. True colour is needed.

How to run:
  python3 water_ripples.py
  The run lasts about 1,140 frames (around 38 seconds). Press Ctrl+C to stop early.
"""

import math, random, sys, time

W, H = 64, 64                           # water tank pixels (64 cols x 32 half-block rows)
cur = [[0.0] * W for _ in range(H)]
prv = [[0.0] * W for _ in range(H)]
DAMP = 0.986
random.seed(7)

def color(v):
    c = max(-1.0, min(1.0, v * 1.35))
    if c >= 0:
        return (int(8 + 235 * c * c), int(38 + 215 * c), int(82 + 173 * c))
    k = -c
    return (int(8 * (1 - k)), int(38 * (1 - 0.92 * k)), int(82 * (1 - 0.78 * k)))

def step_waves():
    global cur, prv
    nxt = [[0.0] * W for _ in range(H)]
    for y in range(1, H - 1):
        c, p, n = cur[y], prv[y], nxt[y]
        up, dn = cur[y - 1], cur[y + 1]
        for x in range(1, W - 1):
            n[x] = ((c[x - 1] + c[x + 1] + up[x] + dn[x]) * 0.5 - p[x]) * DAMP
    prv, cur = cur, nxt

def splash(cx, cy, amp):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cur[cy + dy][cx + dx] += amp / (1 + dx * dx + dy * dy)

def render(mode):
    out = ["\x1b[H\x1b[2J"]
    for row in range(0, H, 2):
        line = []
        r0, r1 = cur[row], cur[row + 1]
        for col in range(W):
            t, b = color(r0[col]), color(r1[col])
            line.append(f"\x1b[38;2;{t[0]};{t[1]};{t[2]};48;2;{b[0]};{b[1]};{b[2]}m\u2580")
        out.append("".join(line) + "\x1b[0m\n")
    out.append(f"\x1b[38;2;80;220;255m {mode:<62}\x1b[0m\n")
    sys.stdout.write("".join(out)); sys.stdout.flush()

for frame in range(1140):
    if frame < 570:
        s = math.sin(frame * 0.45) * 1.9
        cur[32][20] = s; cur[32][44] = s        # two waves in phase
        mode = "2 WAVES IN PHASE  (bright crests + dark dead zones)"
    elif frame < 810:
        s = math.sin(frame * 0.45) * 1.9
        cur[32][20] = s; cur[32][44] = -s       # opposite phase: center cancels!
        mode = "OPPOSITE PHASE    (center line cancels to zero!)"
    else:
        if frame % 12 == 0:
            splash(random.randint(8, W - 9), random.randint(8, H - 9), 1.6)
        mode = "RAINSTORM         (same 3-line wave equation)"
    step_waves()
    render(mode)
    time.sleep(1 / 30)
