#!/usr/bin/env python3
"""
Turing Patterns (Gray-Scott Reaction-Diffusion) in Python
=========================================================
Featured on: Code Crunch (@codecrunch98)
Short Title: How 2 Lines of Python Grow Leopard Spots & Zebra Stripes #python

What it does
------------
Simulates Alan Turing's morphogenesis patterns using the 2-line Gray-Scott
reaction-diffusion equations in pure Python (NumPy + Pillow):
  - Chemical U (activator) and Chemical V (inhibitor) diffuse on a 2D grid
  - Tiny changes in feed rate (F) and kill rate (k) morph the same math from:
      * Leopard Spots / Mitosis (F=0.0350, k=0.0650)
      * Zebra Stripes           (F=0.0420, k=0.0600)
      * Glowing Coral Mazes     (F=0.0545, k=0.0620)
  - Renders with a bioluminescent obsidian -> emerald-teal -> gold palette
  - Zero randomness after the initial seed frame

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a high-res PNG render (default: turing_patterns.png)
  python3 turing_patterns.py

  # Render a 12-second 30 fps morphing MP4 animation (requires ffmpeg)
  python3 turing_patterns.py --video turing_patterns.mp4 --seconds 12 --fps 30
"""
import argparse
import subprocess
import numpy as np
from PIL import Image


def laplacian(grid):
    """9-point isotropic discrete Laplacian with periodic wrap-around."""
    return (
        0.20 * (np.roll(grid, 1, 0) + np.roll(grid, -1, 0) + np.roll(grid, 1, 1) + np.roll(grid, -1, 1))
        + 0.05 * (
            np.roll(np.roll(grid, 1, 0), 1, 1)
            + np.roll(np.roll(grid, 1, 0), -1, 1)
            + np.roll(np.roll(grid, -1, 0), 1, 1)
            + np.roll(np.roll(grid, -1, 0), -1, 1)
        )
        - grid
    )


def init_grid(h=256, w=256, seed=7):
    rng = np.random.default_rng(seed)
    u = np.ones((h, w), dtype=np.float32)
    v = np.zeros((h, w), dtype=np.float32)
    for _ in range(28):
        cy = rng.integers(20, h - 20)
        cx = rng.integers(20, w - 20)
        r = rng.integers(4, 9)
        u[cy - r : cy + r, cx - r : cx + r] = 0.50
        v[cy - r : cy + r, cx - r : cx + r] = 0.25
    return u, v


def step_gray_scott(u, v, F, k, Du=0.20, Dv=0.10, steps=16):
    for _ in range(steps):
        uvv = u * v * v
        # The iconic 2 lines of Turing reaction-diffusion math:
        u += Du * laplacian(u) - uvv + F * (1.0 - u)
        v += Dv * laplacian(v) + uvv - (F + k) * v
        np.clip(u, 0.0, 1.0, out=u)
        np.clip(v, 0.0, 1.0, out=v)
    return u, v


def colorize(v):
    """Map chemical V concentration to bioluminescent obsidian -> teal -> gold."""
    x = np.clip(v * 2.6, 0.0, 1.0)
    r = np.clip(10 + 18 * x + 235 * (x ** 2.6), 0, 255)
    g = np.clip(14 + 215 * (x ** 0.95) + 40 * (x ** 2.2), 0, 255)
    b = np.clip(28 + 185 * (x ** 0.75) - 65 * (x ** 2.4), 0, 255)
    rgb = np.stack([r, g, b], axis=2).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def main():
    parser = argparse.ArgumentParser(description="Turing Patterns (Gray-Scott) in Python")
    parser.add_argument("--out", default="turing_patterns.png", help="Output PNG path")
    parser.add_argument("--video", default=None, help="Optional output MP4 path (requires ffmpeg)")
    parser.add_argument("--seconds", type=float, default=12.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate")
    args = parser.parse_args()

    u, v = init_grid(256, 256, seed=7)
    if args.video:
        n_frames = int(args.seconds * args.fps)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", "1024x1024", "-r", str(args.fps),
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n_frames):
            frac = i / max(1, n_frames - 1)
            if frac < 0.35:
                F, k = 0.0350, 0.0650  # Leopard spots
            elif frac < 0.70:
                F, k = 0.0420, 0.0600  # Zebra stripes
            else:
                F, k = 0.0545, 0.0620  # Coral maze
            u, v = step_gray_scott(u, v, F, k, steps=18)
            img = colorize(v).resize((1024, 1024), Image.BICUBIC)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"Saved {args.video}")
    else:
        u, v = step_gray_scott(u, v, 0.0420, 0.0600, steps=2800)
        colorize(v).resize((1024, 1024), Image.BICUBIC).save(args.out)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
