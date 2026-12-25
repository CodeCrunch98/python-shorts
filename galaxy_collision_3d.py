#!/usr/bin/env python3
"""
3D Galaxy Collision Simulation in Python
=======================================
Featured on: Code Crunch (@codecrunch98)
Short Title: 3D Galaxy Collision Simulation in Python (180,000 Particles) #python

What it does
------------
Simulates two spiral galaxies colliding in 3D using 180,000 glowing particles
and a restricted N-body gravity model, rendered in pure Python (NumPy + Pillow):
  - Each galaxy is an exponential disk with two logarithmic spiral arms and a
    bright central bulge, tilted at its own inclination
  - Every star orbits under the softened gravity of both galaxy cores
    (leapfrog integration), so the close passage strips stars into tidal
    bridges, loops, and long tidal tails
  - The two cores themselves attract each other and swing past on a bound orbit
  - One galaxy glows icy blue, the other warm gold, with white-hot cores
  - 3-pass float32 HDR additive bloom with ACES filmic tone mapping
  - Smooth 3D perspective camera orbit over a deep-space starfield

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a high-res PNG of the collision (default: galaxy_collision_3d.png)
  python3 galaxy_collision_3d.py

  # Render a 12-second 30 fps MP4 of the approach and collision (requires ffmpeg)
  python3 galaxy_collision_3d.py --video galaxy_collision_3d.mp4 --seconds 12 --fps 30

  # Change the particle count
  python3 galaxy_collision_3d.py --particles 60000
"""
import argparse
import math
import subprocess
import numpy as np
from PIL import Image

G = 1.0
EPS = 0.09
M1, M2 = 1.0, 0.75


def _box_blur_1d(arr, radius, axis):
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pad_width = [(0, 0), (0, 0), (0, 0)]
    pad_width[axis] = (radius, radius)
    pad = np.pad(arr, pad_width, mode="edge")
    cs = np.cumsum(pad, axis=axis, dtype=np.float32)
    z_shape = list(arr.shape)
    z_shape[axis] = 1
    cs = np.concatenate([np.zeros(z_shape, dtype=np.float32), cs], axis=axis)
    if axis == 0:
        return (cs[k:, :, :] - cs[:-k, :, :]) / float(k)
    return (cs[:, k:, :] - cs[:, :-k, :]) / float(k)


def gaussian_blur(arr, radius, passes=3):
    out = arr
    for _ in range(passes):
        out = _box_blur_1d(out, radius, axis=0)
        out = _box_blur_1d(out, radius, axis=1)
    return out


def downsample(arr, factor):
    h, w, c = arr.shape
    nh, nw = h // factor, w // factor
    return arr[: nh * factor, : nw * factor].reshape(nh, factor, nw, factor, c).mean(axis=(1, 3))


def upsample(arr, target_h, target_w):
    sh, sw, _ = arr.shape
    y = np.linspace(0, sh - 1, target_h, dtype=np.float32)
    x = np.linspace(0, sw - 1, target_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    tmp = arr[y0] * (1.0 - wy) + arr[y1] * wy
    return tmp[:, x0] * (1.0 - wx) + tmp[:, x1] * wx


def splat(buf, sx, sy, cr, cg, cb):
    h, w = buf[0].shape
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    fx = sx - ix
    fy = sy - iy
    ok = (ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)
    ix, iy, fx, fy = ix[ok], iy[ok], fx[ok], fy[ok]
    cr, cg, cb = cr[ok], cg[ok], cb[ok]
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(buf[0], (iy + dy, ix + dx), cr * wgt)
        np.add.at(buf[1], (iy + dy, ix + dx), cg * wgt)
        np.add.at(buf[2], (iy + dy, ix + dx), cb * wgt)


def make_disk(rng, n, radius, thick, arms=2):
    r = np.clip(rng.exponential(radius * 0.38, n), 0, radius * 1.6)
    arm = rng.integers(0, arms, n)
    theta = arm * (2 * np.pi / arms) + np.log(r / (radius * 0.12) + 1.0) * 2.4
    theta = theta + rng.normal(0, 0.28 + 0.25 * np.clip(1 - r / radius, 0, 1), n)
    scatter = rng.random(n) < 0.30
    theta[scatter] = rng.uniform(0, 2 * np.pi, scatter.sum())
    z = rng.normal(0, thick, n) * np.exp(-r / (radius * 0.8))
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1), r


def rot_matrix(incl, node):
    ci, si = math.cos(incl), math.sin(incl)
    cn, sn = math.cos(node), math.sin(node)
    rx = np.array([[1, 0, 0], [0, ci, -si], [0, si, ci]])
    rz = np.array([[cn, -sn, 0], [sn, cn, 0], [0, 0, 1]])
    return rz @ rx


class GalaxyCollision:
    """Two spiral galaxies on a bound close-passage orbit."""

    def __init__(self, particles=180000, seed=7, impact=1.1):
        rng = np.random.default_rng(seed)
        n_each = particles // 2
        c1 = np.array([-2.6, -1.1, 0.25])
        c2 = np.array([2.6, 1.2, -0.25]) + np.array([0.0, 0.0, impact])
        vrel = np.array([-0.50, -0.20, -0.02])
        v1 = -vrel * M2 / (M1 + M2)
        v2 = vrel * M1 / (M1 + M2)
        p1, r1 = make_disk(rng, n_each, 1.15, 0.035)
        p2, r2 = make_disk(rng, particles - n_each, 0.95, 0.032)
        R1 = rot_matrix(math.radians(18), math.radians(20))
        R2 = rot_matrix(math.radians(34), math.radians(-50))
        p1 = p1 @ R1.T
        p2 = p2 @ R2.T

        def circ_vel(p, mass, Rm, sign):
            normal = Rm @ np.array([0.0, 0.0, 1.0])
            tang = np.cross(normal, p)
            tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
            rr = np.linalg.norm(p, axis=1)
            vc = np.sqrt(G * mass * rr / (rr + 0.10)) * 0.9
            return sign * tang * vc[:, None]

        v1p = circ_vel(p1, M1, R1, 1.0) + v1
        v2p = circ_vel(p2, M2, R2, -1.0) + v2
        self.pos = np.concatenate([p1 + c1, p2 + c2])
        self.vel = np.concatenate([v1p, v2p])
        self.gal = np.concatenate([np.zeros(n_each, np.int8), np.ones(particles - n_each, np.int8)])
        self.rad0 = np.concatenate([r1, r2]).astype(np.float32)
        self.tint = rng.uniform(0.85, 1.15, particles).astype(np.float32)
        self.cores = np.stack([c1, c2])
        self.cvel = np.stack([v1, v2])
        self.masses = np.array([M1, M2])
        self.acc = self._acc_particles()
        self.cacc = self._acc_cores()
        self.time = 0.0

    def _acc_particles(self):
        a = np.zeros_like(self.pos)
        for k in range(2):
            d = self.cores[k] - self.pos
            r2 = np.sum(d * d, axis=1) + EPS * EPS
            a += G * self.masses[k] * d / (r2[:, None] ** 1.5)
        return a

    def _acc_cores(self):
        a = np.zeros_like(self.cores)
        d = self.cores[1] - self.cores[0]
        f = G * d / (np.dot(d, d) + 0.25 ** 2) ** 1.5
        a[0] = f * self.masses[1]
        a[1] = -f * self.masses[0]
        return a

    def step(self, dt=0.012, substeps=4):
        for _ in range(substeps):
            self.vel += 0.5 * dt * self.acc
            self.cvel += 0.5 * dt * self.cacc
            self.pos += dt * self.vel
            self.cores += dt * self.cvel
            self.acc = self._acc_particles()
            self.cacc = self._acc_cores()
            self.vel += 0.5 * dt * self.acc
            self.cvel += 0.5 * dt * self.cacc
            self.time += dt

    def center(self):
        return (self.cores[0] * M1 + self.cores[1] * M2) / (M1 + M2)


def render(sim, width, height, yaw, pitch, zoom=1.0):
    P = (sim.pos - sim.center()).astype(np.float32)
    rr = np.linalg.norm(P, axis=1)
    ext = float(np.percentile(rr, 99.3))
    frame_ext = max(ext, 3.6) / zoom
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    c = P @ (Rp @ Ry).T
    dist = 14.0
    z = c[:, 2] + dist
    f = width * 0.43 * dist / frame_ext
    sx = width * 0.5 + f * c[:, 0] / z
    syy = height * 0.5 - f * c[:, 1] / z

    core = np.exp(-sim.rad0 / 0.20)
    col = np.empty((len(P), 3), np.float32)
    g0 = sim.gal == 0
    g1 = ~g0
    col[g0, 0] = 0.22 + 0.78 * core[g0]
    col[g0, 1] = 0.50 + 0.50 * core[g0]
    col[g0, 2] = 1.05
    col[g1, 0] = 1.10
    col[g1, 1] = 0.52 + 0.46 * core[g1]
    col[g1, 2] = 0.16 + 0.78 * core[g1]
    col *= sim.tint[:, None]
    gain = 0.20 * np.clip(dist / z, 0.6, 1.4) * (180000 / max(len(P), 1)) ** 0.5

    buf = [np.zeros((height, width), np.float32) for _ in range(3)]
    rng = np.random.default_rng(11)
    stars = rng.uniform([0, 0], [width, height], (int(1600 * width * height / (1080 * 1040)), 2))
    sb = (rng.power(0.4, len(stars)) * 0.55 + 0.08).astype(np.float32)
    splat(buf, stars[:, 0], stars[:, 1], sb * 0.85, sb * 0.85, sb)
    splat(buf, sx, syy, col[:, 0] * gain, col[:, 1] * gain, col[:, 2] * gain)

    hdr = np.stack(buf, axis=2)
    b1 = upsample(gaussian_blur(downsample(hdr, 2), 4), height, width)
    b2 = upsample(gaussian_blur(downsample(hdr, 4), 8), height, width)
    b3 = upsample(gaussian_blur(downsample(hdr, 8), 10), height, width)
    hdr = hdr + 0.62 * b1 + 0.42 * b2 + 0.28 * b3
    x = np.maximum(0.0, hdr * 1.15)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    rgb = np.clip(np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.15) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def main():
    parser = argparse.ArgumentParser(description="3D Galaxy Collision Simulation in Python")
    parser.add_argument("--out", default="galaxy_collision_3d.png", help="Output PNG path")
    parser.add_argument("--video", default=None, help="Optional output MP4 path (requires ffmpeg)")
    parser.add_argument("--seconds", type=float, default=12.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate")
    parser.add_argument("--particles", type=int, default=180000, help="Number of particles")
    args = parser.parse_args()

    print(f"Spawning {args.particles:,} stars in two spiral galaxies...")
    sim = GalaxyCollision(particles=args.particles)

    if args.video:
        n_frames = int(args.seconds * args.fps)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", "1080x1080", "-r", str(args.fps),
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n_frames):
            u = i / max(n_frames - 1, 1)
            img = render(sim, 1080, 1080, yaw=0.35 + u * 2.2, pitch=0.50 + 0.18 * math.sin(u * 3.0))
            proc.stdin.write(img.tobytes())
            sim.step(substeps=3)
            if (i + 1) % 30 == 0:
                print(f"  frame {i + 1}/{n_frames}")
        proc.stdin.close()
        proc.wait()
        print(f"Saved {args.video}")
    else:
        # Advance to the moment the tidal bridges and tails are fully drawn out
        for _ in range(230):
            sim.step(substeps=3)
        img = render(sim, 1080, 1080, yaw=0.9, pitch=0.55)
        img.save(args.out)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
