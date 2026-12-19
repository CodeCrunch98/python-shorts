"""
Spinning Circles Drew This Star in Python
Code Crunch (@codecrunch98)

Draws a five-point star using chains of spinning circles, the idea behind the Fourier transform.
The star's outline is broken down into spinning circles (Fourier terms), each with its own
speed, size and starting angle. The circles are joined tip to tail, and the tip of the last
circle traces the star. It starts with 1 circle, then 2, 4 and 10, and finishes with 50 circles,
where the star becomes clear. Drawn with braille characters and true colour.

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 44x23 characters. True colour is needed.

How to run:
  python3 fourier_circles.py
  The run lasts about 37 seconds. Press Ctrl+C to stop early.
"""

import cmath, math, time

COLS, ROWS = 44, 22                     # terminal characters
W, H = COLS * 2, ROWS * 4               # braille dots: 88 x 88
N = 240                                 # points along the star

def star():                             # a 5-point star, walked at even speed
    corners = [(41 if k % 2 == 0 else 13) * cmath.exp(1j * (k * math.pi / 5 - math.pi / 2))
               for k in range(10)]
    pts = []
    for k in range(10):
        a, b = corners[k], corners[(k + 1) % 10]
        for i in range(N // 10):
            pts.append(a + (b - a) * i / (N // 10))
    return pts

PATH = star()                           # centred on 0
CENTER = complex(44, 47)                # where it is drawn
# Fourier transform: each term is one spinning circle (speed, size, start angle)
TERMS = []
for f in range(-N // 2, N // 2):
    c = sum(p * cmath.exp(-2j * math.pi * f * n / N) for n, p in enumerate(PATH)) / N
    TERMS.append((f, c))
TERMS.sort(key=lambda t: -abs(t[1]))    # biggest circles first

def show(dots, text):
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
    rows.append(f"\x1b[38;5;250m {text}\x1b[0m")
    print("\x1b[H\x1b[2J" + "\n".join(rows), flush=True)
    time.sleep(1 / 30)

def put(dots, z, colour):
    x, y = round(z.real), round(z.imag)
    if 0 <= x < W and 0 <= y < H:
        dots[(x, y)] = colour

def draw(k, frames):
    trace = []
    for fr in range(frames):
        t = (fr % 165) / 165             # one trip around the star = 165 frames
        dots, z = {}, CENTER
        for f, c in TERMS[:k]:           # add the circles, tip to tail
            r = abs(c)
            for i in range(max(8, int(r * 6))):           # circle outline
                put(dots, z + r * cmath.exp(2j * math.pi * i / max(8, int(r * 6))), (55, 65, 95))
            nz = z + c * cmath.exp(2j * math.pi * f * t)  # spin it
            for i in range(11):                           # the arm
                put(dots, z + (nz - z) * i / 10, (170, 180, 200))
            z = nz
        trace.append(z)
        for a, b in zip(trace, trace[1:]):                # what the tip has drawn
            for i in range(4):
                put(dots, a + (b - a) * i / 4, (255, 200, 60))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                put(dots, z + complex(dx, dy), (255, 80, 160))
        show(dots, f"circles: {k}")

if __name__ == "__main__":
    for k in (1, 2, 4, 10):
        draw(k, 165)
    draw(50, 450)
