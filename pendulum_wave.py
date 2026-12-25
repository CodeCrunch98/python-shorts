#!/usr/bin/env python3
"""
Pendulum Wave Simulation in Python
==================================
Featured on: Code Crunch (@codecrunch98)
Short Title: This Pendulum Wave in Python Is So Satisfying #python

What it does
------------
Animates a pendulum wave: 15 pendulums released together, perfectly in sync,
that drift apart into traveling waves, scramble into apparent chaos, and then
line up again, rendered in pure Python (NumPy + Pillow):
  - Pendulum i is tuned to complete (30 + i) swings in one 60-second cycle,
    so its period is T / (30 + i)
  - String length follows the pendulum law L = g * (period / 2*pi)^2, so each
    string is slightly shorter than the one beside it
  - Each bob swings as theta = A * cos(2*pi * t / period)
  - After exactly 60 seconds every pendulum has completed a whole number of
    swings and the row is back in sync
  - Glowing bobs with motion trails, drawn in a 3/4 perspective view
  - Zero randomness: the motion is pure gravity, length, and time

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a PNG of the wave (default: pendulum_wave.png)
  python3 pendulum_wave.py

  # Render a 12-second 30 fps MP4 of one full cycle (requires ffmpeg)
  python3 pendulum_wave.py --video pendulum_wave.mp4 --seconds 12 --fps 30
"""
import argparse
import math
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

N_PEND = 15
CYCLE = 60.0
BASE_SWINGS = 30
AMP = 0.62


def state(tp):
    idx = np.arange(N_PEND)
    period = CYCLE / (BASE_SWINGS + idx)
    length_ratio = (period / period[0]) ** 2
    theta = AMP * np.cos(2 * np.pi * tp / period)
    return theta, length_ratio


def palette(i):
    u = i / (N_PEND - 1)
    if u < 0.5:
        k = u / 0.5
        return (int(60 + 150 * k), int(230 - 90 * k), 255)
    k = (u - 0.5) / 0.5
    return (int(210 + 45 * k), int(140 - 10 * k), int(255 - 170 * k))


def render(tp, size=1080, trail=None):
    W = H = size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W * 0.5) / W) ** 2 + ((yy - H * 0.45) / H) ** 2)
    glow = np.clip(1.0 - r * 1.6, 0, 1) ** 1.5
    bg = np.stack([6 + 16 * glow, 7 + 12 * glow, 14 + 30 * glow], axis=2)
    img = Image.fromarray(bg.astype(np.uint8), "RGB").convert("RGBA")
    lines = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lines)
    hd = ImageDraw.Draw(halo)

    theta, lr = state(tp)
    s = size / 1080.0
    x_left, x_right = 230 * s, 860 * s
    y_front, y_back = 250 * s, 120 * s
    L_front = 700 * s

    def project(i, th):
        u = i / (N_PEND - 1)
        px = x_left + (x_right - x_left) * u
        py = y_front + (y_back - y_front) * u
        scale = 1.0 - 0.30 * u
        L = L_front * lr[i] * scale
        bx = px + L * math.sin(th) * 0.40
        by = py + L * math.cos(th) * 0.86
        return px, py, bx, by, scale

    p0 = project(0, 0.0)
    p1 = project(N_PEND - 1, 0.0)
    ld.line([(p0[0] - 60 * s, p0[1] + 6 * s), (p1[0] + 50 * s, p1[1] - 4 * s)], fill=(70, 80, 110, 255), width=max(2, int(14 * s)))

    bobs = []
    for i in range(N_PEND - 1, -1, -1):
        px, py, bx, by, scale = project(i, float(theta[i]))
        col = palette(i)
        ld.line([(px, py), (bx, by)], fill=(190, 200, 225, 170), width=max(1, int(2 * s)))
        rad = 26 * s * scale
        hd.ellipse([bx - rad * 2.2, by - rad * 2.2, bx + rad * 2.2, by + rad * 2.2], fill=(*col, 70))
        bobs.append((bx, by, rad, col))
    if trail:
        for pts in trail:
            for i, (x, y) in enumerate(pts):
                pass
        for k in range(1, len(trail)):
            a = int(140 * (k / len(trail)) ** 1.6)
            for i in range(N_PEND):
                ld.line([trail[k - 1][i], trail[k][i]], fill=(*palette(i), a), width=max(1, int(4 * s)))

    halo = halo.filter(ImageFilter.GaussianBlur(12 * s))
    img = Image.alpha_composite(img, lines)
    img = Image.alpha_composite(img, halo)
    bd = ImageDraw.Draw(img)
    for bx, by, rad, col in bobs:
        bd.ellipse([bx - rad, by - rad, bx + rad, by + rad], fill=(*col, 255))
    positions = []
    for i in range(N_PEND):
        _, _, bx, by, _ = project(i, float(theta[i]))
        positions.append((bx, by))
    return img.convert("RGB"), positions


def main():
    parser = argparse.ArgumentParser(description="Pendulum Wave Simulation in Python")
    parser.add_argument("--out", default="pendulum_wave.png", help="Output PNG path")
    parser.add_argument("--video", default=None, help="Optional output MP4 path (requires ffmpeg)")
    parser.add_argument("--seconds", type=float, default=12.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate")
    args = parser.parse_args()

    if args.video:
        n_frames = int(args.seconds * args.fps)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", "1080x1080", "-r", str(args.fps),
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        trail = []
        for k in range(n_frames):
            # play one full 60-second physics cycle across the video
            tp = CYCLE * k / max(n_frames - 1, 1)
            img, pos = render(tp, 1080, trail)
            trail.append(pos)
            if len(trail) > 10:
                trail.pop(0)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"Saved {args.video}")
    else:
        # a moment where the traveling wave is clearly visible
        img, _ = render(CYCLE * 0.22)
        img.save(args.out)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
