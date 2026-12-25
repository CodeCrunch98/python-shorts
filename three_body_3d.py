#!/usr/bin/env python3
"""
3D Three-Body Problem Simulation in Python (150,000 Particles)
=============================================================

Three equal-mass stars start on the Chenciner-Montgomery figure-eight orbit,
the famous periodic solution where all three bodies chase each other around a
single figure-eight curve. At t = 2.5 s a small velocity kick is applied.
The figure-eight is delicate: the nudge grows into gravitational chaos, and a
few seconds later one star is flung out into deep space while the other two
lock into a tight binary.

Each star carries a glowing halo and a luminous trail made of particles
(150,000 in total). Positions are splatted with bilinear weights using
np.add.at, then lit with a 3-pass HDR bloom. A perspective camera slowly
orbits the system in 3D and pulls back as the ejected star leaves.

Requirements: numpy, pillow (and ffmpeg on PATH to write an MP4).

Usage:
    python3 three_body_3d.py --out three_body.mp4
    python3 three_body_3d.py --still frame.png --time 12.0
"""
import argparse
import math
import shutil
import subprocess

import numpy as np
from PIL import Image

W, H = 1080, 1080
FPS = 30
DURATION = 24.0
PERT_T = 2.50
DROP_T = 6.50
N_PART = 150_000
REC = 0.004

STAR_COLS = np.array([
    [0.20, 0.85, 1.20],   # cyan
    [1.20, 0.78, 0.20],   # gold
    [1.20, 0.26, 0.78],   # magenta
], np.float32)

# Chenciner-Montgomery figure-eight initial conditions (G = 1, equal masses)
FIG8_P = np.array([[-0.97000436, 0.24308753, 0.0],
                   [0.97000436, -0.24308753, 0.0],
                   [0.0, 0.0, 0.0]])
FIG8_V = np.array([[0.4662036850, 0.4323657300, 0.0],
                   [0.4662036850, 0.4323657300, 0.0],
                   [-0.93240737, -0.86473146, 0.0]])
PHASE = 0.55
KICK = np.array([[-0.035, -0.087, 0.055],
                 [0.080, 0.075, 0.054],
                 [-0.045, 0.012, -0.108]])


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0 + 1e-9))
    return t * t * (3.0 - 2.0 * t)


def accelerations(p, m):
    """Newtonian gravity, G = 1, no softening."""
    a = np.zeros_like(p)
    for i in range(3):
        for j in range(3):
            if i != j:
                d = p[j] - p[i]
                a[i] += m[j] * d / (d @ d) ** 1.5
    return a


def integrate(p, v, T, dt=0.0005, backward=False):
    """Velocity Verlet integration, recording a sample every REC seconds."""
    sgn = -1.0 if backward else 1.0
    m = np.ones(3)
    n = int(round(T / dt))
    stride = max(1, int(round(REC / dt)))
    out = [p.copy()]
    a = accelerations(p, m)
    for s in range(1, n + 1):
        v = v + 0.5 * dt * a * sgn
        p = p + dt * v * sgn
        a = accelerations(p, m)
        v = v + 0.5 * dt * a * sgn
        if s % stride == 0:
            out.append(p.copy())
    return np.array(out, np.float32)


def advance(p, v, T, dt=0.0005):
    m = np.ones(3)
    a = accelerations(p, m)
    for _ in range(int(round(T / dt))):
        v = v + 0.5 * dt * a
        p = p + dt * v
        a = accelerations(p, m)
        v = v + 0.5 * dt * a
    return p, v


class ThreeBodyScene:
    def __init__(self, n_particles=N_PART):
        p, v = advance(FIG8_P.copy(), FIG8_V.copy(), PHASE)
        back = integrate(p, v, 10.0, backward=True)[::-1]
        fwd = integrate(p, v, 4.0)
        self.U = np.concatenate([back[:-1], fwd], axis=0)
        self.u0 = len(back) - 1
        self.S = integrate(p, v + KICK, 58.0)

        rng = np.random.default_rng(8)
        self.stars = rng.uniform([0, 0], [W, H], (1400, 2)).astype(np.float32)
        self.sb = (rng.power(0.4, 1400) * 0.45 + 0.06).astype(np.float32)
        per = n_particles // 3
        body, kind, u, ang, rad, jit, spin, incl = [], [], [], [], [], [], [], []
        for b in range(3):
            n_tr = int(per * 0.74)
            n_ha = per - n_tr
            for n, k in ((n_tr, 0), (n_ha, 1)):
                body.append(np.full(n, b))
                kind.append(np.full(n, k))
                u.append(rng.power(1.6, n) if k == 0 else rng.uniform(0, 1, n))
                ang.append(rng.uniform(0, 2 * np.pi, n))
                r = np.abs(rng.normal(0, 1.0, n))
                rad.append(r if k == 0 else r ** 0.8)
                jit.append(rng.uniform(0.7, 1.3, n))
        self.body = np.concatenate(body).astype(np.int32)
        self.kind = np.concatenate(kind).astype(np.int32)
        self.u = np.concatenate(u).astype(np.float32)
        self.ang = np.concatenate(ang).astype(np.float32)
        self.rad = np.concatenate(rad).astype(np.float32)
        self.jit = np.concatenate(jit).astype(np.float32)
        n = len(self.body)
        self.spin = (rng.uniform(0.6, 1.8, n) * rng.choice([-1, 1], n)).astype(np.float32)
        self.incl = rng.normal(0, 1, n).astype(np.float32)

    def sample(self, s):
        """Star positions at story time s, where s = 0 is the perturbation."""
        s = np.asarray(s, dtype=np.float64)
        out = np.empty(s.shape + (3, 3), np.float32)

        def interp(arr, idx):
            i0 = np.clip(np.floor(idx).astype(np.int64), 0, len(arr) - 2)
            f = np.clip(idx - i0, 0, 1)[..., None, None]
            return arr[i0] * (1 - f) + arr[i0 + 1] * f

        pre = s < 0
        if pre.any():
            out[pre] = interp(self.U, self.u0 + s[pre] / REC)
        if (~pre).any():
            out[~pre] = interp(self.S, s[~pre] / REC)
        return out


def story_time(t):
    """Map video time to simulation time: real pace, then faster chaos, then escape."""
    if t < PERT_T:
        return (t - PERT_T) * 1.7
    if t < DROP_T:
        return (t - PERT_T) / (DROP_T - PERT_T) * 23.6
    return 23.6 + (t - DROP_T) / (DURATION - DROP_T) * (52.0 - 23.6)


def camera_rotation(t):
    yaw = 0.25 + 0.16 * t + 0.03 * smoothstep(DROP_T, DROP_T + 3.0, t) * (t - DROP_T)
    pitch = 0.42 + 0.16 * math.sin(t * 0.33) + 0.10 * smoothstep(PERT_T, 12.0, t)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return rp @ ry


def box_blur(arr, radius, axis):
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    pad = np.pad(arr, pad_width, mode="edge")
    cs = np.cumsum(pad, axis=axis, dtype=np.float32)
    zero_shape = list(cs.shape)
    zero_shape[axis] = 1
    cs = np.concatenate([np.zeros(zero_shape, np.float32), cs], axis=axis)
    hi = [slice(None)] * arr.ndim
    lo = [slice(None)] * arr.ndim
    hi[axis] = slice(k, None)
    lo[axis] = slice(None, -k)
    return (cs[tuple(hi)] - cs[tuple(lo)]) / float(k)


def gaussian_blur(arr, radius, passes=3):
    for _ in range(passes):
        arr = box_blur(box_blur(arr, radius, 0), radius, 1)
    return arr


def resize_bilinear(arr, th, tw):
    sh, sw, _ = arr.shape
    y = np.linspace(0, sh - 1, th, dtype=np.float32)
    x = np.linspace(0, sw - 1, tw, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    tmp = arr[y0] * (1 - wy) + arr[y1] * wy
    return tmp[:, x0] * (1 - wx) + tmp[:, x1] * wx


def splat(bufs, sx, sy, cols):
    h, w = bufs[0].shape
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    fx = sx - ix
    fy = sy - iy
    ok = (ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)
    ix, iy, fx, fy = ix[ok], iy[ok], fx[ok], fy[ok]
    cols = cols[ok]
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                        (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        for c in range(3):
            np.add.at(bufs[c], (iy + dy, ix + dx), cols[:, c] * wgt)


def particles(scene, t):
    s = story_time(t)
    trail_len = 2.6 + 1.6 * smoothstep(DROP_T, DROP_T + 2.0, t)
    b = scene.body
    idx = np.arange(len(b))
    is_tr = scene.kind == 0
    sq = s - np.where(is_tr, scene.u * trail_len, 0.0)
    base = scene.sample(sq)[idx, b]
    tan = scene.sample(sq + 0.03)[idx, b] - scene.sample(sq - 0.03)[idx, b]
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-6
    n1 = np.cross(tan, np.array([0, 0, 1], np.float32))
    bad = np.linalg.norm(n1, axis=1) < 1e-3
    n1[bad] = np.cross(tan[bad], np.array([0, 1, 0], np.float32))
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True) + 1e-6
    n2 = np.cross(tan, n1)
    ang = scene.ang + scene.spin * s * 1.5
    r = np.where(is_tr, (0.035 + 0.05 * scene.u) * scene.rad, 0.16 * scene.rad)
    pos = base + (np.cos(ang)[:, None] * n1 + np.sin(ang)[:, None] * n2) * r[:, None]
    pos[:, 2] += np.where(is_tr, 0.0, scene.incl * 0.05)
    fade = np.where(is_tr, (1.0 - scene.u) ** 1.5 * 0.9 + 0.08, 1.1 * np.exp(-scene.rad * 1.2))
    return pos, (fade * scene.jit).astype(np.float32)


def framing(scene, t):
    cens, exts = [], []
    for dt in np.linspace(-0.35, 0.35, 7):
        tt = max(0.0, t + dt)
        s = story_time(tt)
        cen = scene.sample(np.array([s]))[0].mean(0)
        pts = scene.sample(np.linspace(s - 2.0, s, 12)).reshape(-1, 3)
        c = (pts - cen) @ camera_rotation(tt).T
        cens.append(cen)
        exts.append(max(float(np.linalg.norm(c[:, :2], axis=1).max()), 1.75))
    return np.mean(cens, 0), float(np.max(exts))


def render(scene, t, width=W, height=H):
    bufs = [np.zeros((height, width), np.float32) for _ in range(3)]
    st = scene.stars.copy()
    st[:, 0] = (st[:, 0] * width / W - t * 2.0) % width
    st[:, 1] = st[:, 1] * height / H
    splat(bufs, st[:, 0], st[:, 1], np.stack([scene.sb * 0.8, scene.sb * 0.85, scene.sb * 1.05], 1))

    pos, fade = particles(scene, t)
    cen, ext = framing(scene, t)
    rot = camera_rotation(t)
    c = (pos - cen) @ rot.T
    dist = 12.0
    z = c[:, 2] + dist
    f = width * 0.40 * dist / (ext * 1.18)
    cx, cy = width * 0.5, height * 0.5
    flash = math.exp(-((t - DROP_T) / 0.28) ** 2) if t >= DROP_T - 0.05 else 0.0
    gain = 0.085 * (1.0 + 0.8 * flash) * np.clip(dist / z, 0.6, 1.4) * fade
    splat(bufs, cx + f * c[:, 0] / z, cy - f * c[:, 1] / z, STAR_COLS[scene.body] * gain[:, None])

    stars = scene.sample(np.array([story_time(t)]))[0]
    cc = (stars - cen) @ rot.T
    for k in range(3):
        zc = cc[k, 2] + dist
        px, py = cx + f * cc[k, 0] / zc, cy - f * cc[k, 1] / zc
        col = STAR_COLS[k] * 0.6 + 0.55
        pts, wts = [], []
        for ox, oy, mw in ((0, 0, 1.0), (2, 0, 0.45), (-2, 0, 0.45), (0, 2, 0.45), (0, -2, 0.45),
                           (4, 0, 0.2), (-4, 0, 0.2), (0, 4, 0.2), (0, -4, 0.2)):
            pts.append((px + ox, py + oy))
            wts.append(mw * 7.0 * (1 + 0.8 * flash))
        pts = np.array(pts, np.float32)
        splat(bufs, pts[:, 0], pts[:, 1], col[None, :] * np.array(wts, np.float32)[:, None])

    hdr = np.stack(bufs, axis=2)
    bloom = 0.0
    for factor, radius, weight in ((2, 4, 0.62), (4, 8, 0.42), (8, 10, 0.28)):
        small = hdr[: height // factor * factor, : width // factor * factor]
        small = small.reshape(height // factor, factor, width // factor, factor, 3).mean(axis=(1, 3))
        bloom = bloom + weight * resize_bilinear(gaussian_blur(small, radius), height, width)
    hdr = hdr + bloom * (1.0 + 0.5 * flash)
    x = np.maximum(0.0, hdr * 1.15)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    rgb = np.clip(np.power(np.clip(mapped, 0, 1), 1 / 2.15) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def main():
    ap = argparse.ArgumentParser(description="3D three-body problem simulation in Python")
    ap.add_argument("--particles", type=int, default=N_PART)
    ap.add_argument("--out", default="three_body.mp4")
    ap.add_argument("--still", default=None, help="save a single frame instead of a video")
    ap.add_argument("--time", type=float, default=12.0, help="time of the still frame, in seconds")
    args = ap.parse_args()

    scene = ThreeBodyScene(args.particles)
    if args.still:
        render(scene, args.time).save(args.still)
        print(f"Saved {args.still}")
        return
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required to write the video")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(FPS * DURATION)):
        proc.stdin.write(render(scene, i / FPS).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
