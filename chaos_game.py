"""
I Let Python Place Random Dots… It Drew a Triangle
Code Crunch (@codecrunch98)

Plays the 'chaos game': start at a point, pick one of the corners at random, jump part of the
way toward it, drop a dot, and repeat. Even though every jump is random, the dots form a
fractal. With three corners and halfway jumps it draws the Sierpinski triangle; with six
corners plus the centre and two-thirds jumps it draws a snowflake. Dots are coloured by the
corner that was picked, and drawn with braille characters and true colour.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 46x22 characters. True colour is needed.

How to run:
  python3 chaos_game.py
  The run lasts about 36 seconds. Press Ctrl+C to stop early.
"""

import math, random, time

COLS, ROWS = 46, 21                     # terminal characters
W, H = COLS * 2, ROWS * 4               # braille dots: 92 x 84

def hexagon():                          # 6 corners + the center
    pts = []
    for k in range(6):
        a = math.pi / 3 * k + math.pi / 6
        pts.append((46 + 41 * math.cos(a), 42 + 41 * math.sin(a)))
    return pts + [(46, 42)]

GAMES = [  # name, how far to jump, corners, colours
    ("triangle", 1 / 2, [(46, 2), (1, 81), (90, 81)],
     [(255, 70, 110), (70, 255, 150), (90, 170, 255)]),
    ("snowflake", 2 / 3, hexagon(),
     [(120, 220, 255), (255, 255, 255), (160, 190, 255)] * 2
     + [(255, 214, 90)]),
]

def show(dots, corners, extra, text):
    cells = {}
    for (x, y), c in dots.items():
        cells[(x, y)] = c
    for (x, y), c in extra:
        cells[(round(x), round(y))] = c
    rows = []
    for cy in range(ROWS):
        row = ""
        for cx in range(COLS):
            bits, col = 0, None
            for i, (dx, dy) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0),
                                          (1, 1), (1, 2), (0, 3), (1, 3)]):
                c = cells.get((cx * 2 + dx, cy * 4 + dy))
                if c:
                    bits |= 1 << i
                    col = c
            row += (f"\x1b[38;2;{col[0]};{col[1]};{col[2]}m{chr(0x2800 + bits)}"
                    if bits else " ")
        rows.append(row + "\x1b[0m")
    rows.append(f"\x1b[38;5;250m {text}\x1b[0m")
    print("\x1b[H\x1b[2J" + "\n".join(rows), flush=True)
    time.sleep(1 / 30)

def play(name, jump, corners, colours, slow, frames):
    dots, n = {}, 0
    x, y = W / 2, H / 2                  # start anywhere
    for f in range(frames):
        speed = 1 if f < slow * 12 else int(1.06 ** (f - slow * 12)) + 1
        if f < slow * 12 and f % 12:     # slow start: one dot every 12 frames
            speed = 0
        extra = []
        for _ in range(min(speed, 400)):
            k = random.randrange(len(corners))   # random corner
            cx, cy = corners[k]
            if f < slow * 12:                    # show the jump
                extra = [((x + (cx - x) * i / 30, y + (cy - y) * i / 30), (90, 90, 90))
                         for i in range(31)]
            x += (cx - x) * jump                 # jump part way
            y += (cy - y) * jump
            dots[(round(x), round(y))] = colours[k]  # drop a dot
            n += 1
        if f < slow * 12:
            extra.append(((x, y), (255, 255, 255)))
        corner_marks = [((cx + dx, cy + dy), (255, 255, 255))
                        for cx, cy in corners for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        show(dots, corners, corner_marks + extra,
             f"{name} | jump {'1/2' if jump == 0.5 else '2/3'} | {n:,} dots")

if __name__ == "__main__":
    play(*GAMES[0], slow=10, frames=600)
    play(*GAMES[1], slow=3, frames=480)
