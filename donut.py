"""
This 35-Line Python Script Draws a 3D Donut
Code Crunch (@codecrunch98)

Draws a spinning 3D donut (torus) in ASCII in the terminal. It walks over the surface of the
donut and rotates each point around two axes. Every point is projected onto the screen with
perspective, and a depth buffer (z-buffer) keeps only the closest point for each character.
Each character's brightness comes from how much light hits that spot, picked from a shading
string that goes from '.' (dark) to '@' (bright).

Requirements:
  - Python 3 (standard library only).
  - A terminal with colour support, at least 44x22 characters.

How to run:
  python3 donut.py
  It spins forever. Press Ctrl+C to stop.
"""

import math, time

W, H = 44, 22              # size in characters
LIGHT = ".,-~:;=!*#$@"     # dark -> bright

def frame(A, B):
    zbuf = [0.0] * (W * H)
    out = [" "] * (W * H)
    sA, cA = math.sin(A), math.cos(A)
    sB, cB = math.sin(B), math.cos(B)
    for j in range(0, 628, 7):      # around the tube
        ct, st = math.cos(j/100), math.sin(j/100)
        for i in range(0, 628, 2):  # around the ring
            sp, cp = math.sin(i/100), math.cos(i/100)
            r = ct + 2              # tube radius 1, ring 2
            D = 1 / (sp*r*sA + st*cA + 5)   # 1/depth
            t = sp*r*cA - st*sA
            x = int(W/2 + W*.6*D*(cp*r*cB - t*sB))
            y = int(H/2 + H*.6*D*(cp*r*sB + t*cB))
            L = ((st*sA - sp*ct*cA)*cB - sp*ct*sA
                 - st*cA - cp*ct*sB)        # light
            k = x + W*y
            if 0 <= x < W and 0 <= y < H and D > zbuf[k]:
                zbuf[k] = D
                out[k] = LIGHT[max(0, int(L*8))]
    rows = range(0, W*H, W)
    return "\n".join("".join(out[k:k+W]) for k in rows)

if __name__ == "__main__":
    A = B = 0.0
    print("\x1b[2J", end="")        # clear screen
    while True:
        print("\x1b[H" + frame(A, B))   # cursor home
        A, B = A + 0.07, B + 0.03
        time.sleep(0.03)
