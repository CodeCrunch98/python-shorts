"""
This Fire Is Made of Text (Python)
Code Crunch (@codecrunch98)

Animates a flickering fire in the terminal, made only of text characters and colours. The
bottom row is kept at maximum heat. Each step, the heat from every cell moves one row up,
drifts slightly left or right and cools down a little at random, which makes the flames rise
and flicker. Heat values are mapped to a palette from black through red and orange to yellow,
and drawn with half-block characters and true colour.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 36x15 characters. True colour is needed.

How to run:
  python3 fire.py
  The run lasts 1,000 frames (about 50 seconds). Press Ctrl+C to stop early.
"""

import random, time
W, H = 36, 30
PALETTE = [               # black -> dark red -> orange -> yellow
    (0, 0, 0), (32, 8, 8), (64, 12, 8), (96, 20, 8),
    (128, 28, 4), (160, 40, 4), (192, 56, 4), (208, 76, 4),
    (224, 100, 4), (232, 128, 8), (240, 156, 12),
    (244, 180, 20), (248, 200, 36), (250, 216, 60),
    (252, 228, 90), (255, 240, 130)]
heat = [[0] * W for _ in range(H)]

def step():
    for x in range(W):
        heat[H - 1][x] = 15          # bottom row always max heat
    for y in range(1, H):
        for x in range(W):
            decay = random.randrange(4)
            nx = min(W - 1, max(0, x - decay + 1))   # drift
            cool = 1 if random.random() < 0.45 else 0
            heat[y - 1][nx] = max(0, heat[y][x] - cool)

def frame():
    rows = []
    for y in range(0, H, 2):   # 2 pixels per cell: half block
        row = ""
        for x in range(W):
            top = PALETTE[heat[y][x]]
            bot = PALETTE[heat[y + 1][x]]
            row += "\x1b[38;2;%d;%d;%dm" % top
            row += "\x1b[48;2;%d;%d;%dm\u2580" % bot
        rows.append(row + "\x1b[0m")
    return "\n".join(rows)

if __name__ == "__main__":
    for n in range(1000):
        step()
        print("\x1b[H\x1b[2J" + frame(), flush=True)
        time.sleep(0.05)
