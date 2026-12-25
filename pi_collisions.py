#!/usr/bin/env python3
"""
Pi from Colliding Blocks in Python
==================================
Featured on: Code Crunch (@codecrunch98)
Short Title: These Two Blocks Calculate Pi in Python #python

What it does
------------
Simulates the classic "colliding blocks compute pi" experiment (Galperin's
billiard) in pure Python with NumPy + Pillow:
  - A small block of mass m = 1 sits between a wall and a big block of mass M
    that slides toward it
  - Every collision is perfectly elastic, so kinetic energy and momentum are
    conserved; hitting the wall simply reverses the small block's velocity
  - Every block-block hit and every wall hit counts as one "clack"
  - When the mass ratio M / m is 100^N, the total number of clacks is the
    first N+1 digits of pi:
        M = 1          ->  3 clacks
        M = 100        ->  31 clacks
        M = 10,000     ->  314 clacks
        M = 1,000,000  ->  3,141 clacks
  - Why: in phase space the state (sqrt(m)*v, sqrt(M)*V) stays on a circle
    (energy conservation), and each collision reflects it by the same angle
    theta = arctan(sqrt(m / M)). The number of reflections before the blocks
    separate for good is pi / theta, which approaches the digits of pi as the
    mass ratio grows
  - The simulation is event-driven: it jumps straight from one collision to
    the next, so even millions of collisions are exact and fast
  - Zero randomness and no trigonometry in the counting: pi falls out of
    plain elastic collisions

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Print the clack count for each mass ratio
  python3 pi_collisions.py

  # Count clacks for one custom big-block mass
  python3 pi_collisions.py --mass 100000000

  # Save a PNG of the setup with the phase-space circle (default: pi_collisions.png)
  python3 pi_collisions.py --image pi_collisions.png --mass 100

  # Render a 10-second 30 fps MP4 of the 1 : 100 run (requires ffmpeg)
  python3 pi_collisions.py --video pi_collisions.mp4 --mass 100 --seconds 10 --fps 30
"""
import argparse
import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw

SMALL_MASS = 1.0
SMALL_W = 0.6          # width of the small block, in arbitrary length units
X_SMALL_START = 1.0    # left edge of the small block
X_BIG_START = 3.0      # left edge of the big block

CYAN = (64, 226, 255)
AMBER = (255, 168, 48)
GOLD = (255, 214, 80)


def elastic_hit(m, M, v1, v2):
    """Velocities after an elastic collision between masses m and M."""
    u1 = ((m - M) * v1 + 2 * M * v2) / (m + M)
    u2 = ((M - m) * v2 + 2 * m * v1) / (m + M)
    return u1, u2


def simulate(big_mass, small_mass=SMALL_MASS):
    """Event-driven simulation. Returns a list of collisions:
    (time, kind, x_small, x_big, v_small_after, v_big_after), kind is 'wall' or 'block'."""
    xs, xb = X_SMALL_START, X_BIG_START
    vs, vb = 0.0, -1.0
    t = 0.0
    collisions = []
    while True:
        # time until the small block hits the wall
        t_wall = xs / -vs if vs < 0 else math.inf
        # time until the two blocks meet
        gap = xb - (xs + SMALL_W)
        closing = vs - vb
        t_block = gap / closing if closing > 1e-12 else math.inf
        if t_wall == math.inf and t_block == math.inf:
            break  # both blocks moving apart to the right: no more collisions
        if t_wall <= t_block:
            t += t_wall
            xs += vs * t_wall
            xb += vb * t_wall
            vs = -vs
            kind = "wall"
        else:
            t += t_block
            xs += vs * t_block
            xb += vb * t_block
            vs, vb = elastic_hit(small_mass, big_mass, vs, vb)
            kind = "block"
        collisions.append((t, kind, xs, xb, vs, vb))
    return collisions


def state_at(collisions, t):
    """Positions and velocities at time t (motion is straight between collisions)."""
    xs, xb, vs, vb, t0 = X_SMALL_START, X_BIG_START, 0.0, -1.0, 0.0
    for tc, _, xc, bc, vc, wc in collisions:
        if tc > t:
            break
        xs, xb, vs, vb, t0 = xc, bc, vc, wc, tc
    dt = t - t0
    return xs + vs * dt, xb + vb * dt


def count_until(collisions, t):
    return sum(1 for c in collisions if c[0] <= t)


def background(W, H):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W * 0.46) / W) ** 2 + ((yy - H * 0.5) / H) ** 2)
    glow = np.clip(1.0 - r * 1.6, 0, 1) ** 1.5
    img = np.stack([6 + 14 * glow, 8 + 14 * glow, 16 + 30 * glow], axis=2)
    return Image.fromarray(img.astype(np.uint8), "RGB")


def render(big_mass, collisions, t, size=1080):
    """Draw the blocks at time t on the left and the phase-space circle on the right."""
    W = H = size
    s = size / 1080.0
    img = background(W, H)
    d = ImageDraw.Draw(img)
    floor = int(H * 0.62)
    wall = int(90 * s)
    d.rectangle([wall - 30 * s, int(H * 0.25), wall, floor], fill=(70, 82, 118))
    d.rectangle([40 * s, floor, W * 0.56, floor + 8 * s], fill=(52, 64, 96))

    xs, xb = state_at(collisions, t)
    scale = 60 * s
    sl = wall + xs * scale
    sr = wall + (xs + SMALL_W) * scale
    bl = wall + xb * scale
    big_w = min(300 * s, W * 0.56 - bl - 10 * s)
    big_w = max(big_w, 120 * s)
    d.rounded_rectangle([sl, floor - 70 * s, sr, floor], radius=int(10 * s), fill=CYAN)
    d.rounded_rectangle([bl, floor - 200 * s, bl + big_w, floor], radius=int(14 * s), fill=AMBER)

    n = count_until(collisions, t)
    d.text((60 * s, 40 * s), f"M = {big_mass:,}   collisions: {n}", fill=(240, 246, 255))

    # phase space: (sqrt(m) * v, sqrt(M) * V) lies on a circle of constant energy
    cx, cy, R = W * 0.78, H * 0.45, W * 0.17
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(90, 110, 150), width=max(1, int(3 * s)))
    # normalise by the circle radius in velocity units: sqrt(M) * 1 (initial speed)
    vscale = math.sqrt(big_mass)
    pts = [(cx, cy + R)] + [(cx + R * c[4] / vscale, cy - R * math.sqrt(big_mass) * c[5] / vscale) for c in collisions]
    for i in range(min(n, len(collisions)) + 1):
        px, py = pts[i]
        d.line([(cx, cy), (px, py)], fill=(120, 104, 50), width=max(1, int(2 * s)))
    for i in range(min(n, len(collisions))):
        px, py = pts[i + 1]
        col = CYAN if collisions[i][1] == "wall" else AMBER
        rr = 6 * s
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col)
    d.text((cx - 90 * s, cy + R + 24 * s), "phase space", fill=GOLD)
    return img


def main():
    p = argparse.ArgumentParser(description="Pi from Colliding Blocks in Python")
    p.add_argument("--mass", type=float, default=None, help="Big-block mass (small block = 1)")
    p.add_argument("--image", default=None, help="Save a PNG of the setup and phase-space circle")
    p.add_argument("--video", default=None, help="Optional output MP4 path (requires ffmpeg)")
    p.add_argument("--seconds", type=float, default=10.0, help="Video duration in seconds")
    p.add_argument("--fps", type=int, default=30, help="Video frame rate")
    args = p.parse_args()

    if args.mass is None and args.image is None and args.video is None:
        print("mass ratio m : M      clacks      digits of pi")
        for k in range(4):
            M = 100 ** k
            n = len(simulate(M))
            print(f"1 : {M:<16,} {n:<11,} {str(n)[0] + '.' + str(n)[1:] if n >= 10 else n}")
        img = render(100, simulate(100), simulate(100)[-1][0])
        img.save("pi_collisions.png")
        print("Saved pi_collisions.png")
        return

    M = args.mass if args.mass is not None else 100
    collisions = simulate(M)
    print(f"mass ratio 1 : {M:,.0f}  ->  {len(collisions):,} collisions")

    if args.image:
        render(M, collisions, collisions[-1][0]).save(args.image)
        print(f"Saved {args.image}")

    if args.video:
        size = 1080
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{size}x{size}", "-r", str(args.fps),
            "-i", "-", "-loglevel", "error", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n_frames = int(args.seconds * args.fps)
        t_end = collisions[-1][0] * 1.08
        for k in range(n_frames):
            t = t_end * k / max(n_frames - 1, 1)
            proc.stdin.write(render(M, collisions, t, size).tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"Saved {args.video}")


if __name__ == "__main__":
    main()
