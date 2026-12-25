#!/usr/bin/env python3
"""
3D Solar System Simulation in Python
===================================
Featured on: Code Crunch (@codecrunch98)
Short Title: 3D Solar System Simulation in Python (180,000 Particles) #python

What it does
------------
Renders the Solar System in 3D using 180,000 glowing particles, drawn in pure
Python with NumPy + Pillow (no GPU, no 3D engine):
  - A blazing golden Sun built from a dense particle ball plus a wispy corona
  - All 8 planets (Mercury to Neptune) as shaded particle spheres, lit from
    the Sun, with Jupiter bands, Earth land patches, and Saturn's particle rings
  - 40,000 asteroid-belt particles between Mars and Jupiter
  - Glowing orbit rings and luminous trails behind every planet
  - Kepler-style orbits: each planet's angle advances with simulated days
    divided by its orbital period, so inner planets sweep faster
  - Simulated days run slowly at first, then accelerate after the beat drop
  - Orbital phases are chosen so that all 8 planets line up on one ray at the
    alignment moment, with a faint alignment beam
  - Smooth 3D perspective camera: close on the Sun, then a pull-back that
    reveals the outer planets, tilting and settling for the alignment
  - 3-pass float32 HDR additive bloom with ACES filmic tone mapping
  - Planet name labels that avoid overlaps, over a deep-space starfield

Note: orbital distances are compressed and periods are artistic so every
orbit fits in frame and the outer planets still move visibly.

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a PNG of the aligned Solar System (default: solar_system_3d.png)
  python3 solar_system_3d.py

  # Save a PNG at a specific moment of the 25-second timeline
  python3 solar_system_3d.py --time 2.0 --out opening.png

  # Render the 25-second 30 fps animation (requires ffmpeg)
  python3 solar_system_3d.py --video solar_system_3d.mp4 --seconds 25 --fps 30

  # Vertical 1080x1920 output instead of the default square 1080x1080
  python3 solar_system_3d.py --width 1080 --height 1920

  # Change the particle count (scaled proportionally across all objects)
  python3 solar_system_3d.py --particles 60000
"""
import argparse
import math
import os
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import math
import numpy as np

# Particle budget (sums to 180,000)
N_SUN = 26000
N_CORONA = 14000
N_AST = 40000
N_ORBIT_EACH = 3500
N_TRAIL_EACH = 2000
N_RING = 14600
PLANET_N = [2200, 3600, 4000, 3000, 11000, 8000, 4800, 4800]

NAMES = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
AU = np.array([0.387, 0.723, 1.000, 1.524, 5.203, 9.537, 19.19, 30.07])
# compressed display radii so all 8 orbits fit and inner planets stay readable
RAD = np.array([2.55, 3.35, 4.15, 5.00, 7.10, 9.30, 12.10, 14.80])
# artistic orbital periods (days) so outer planets still sweep visibly
PERIOD = 88.0 * (AU ** 1.05)
SIZE = np.array([0.075, 0.115, 0.125, 0.095, 0.34, 0.30, 0.20, 0.195])
COL = np.array([
    [0.78, 0.72, 0.64],   # Mercury
    [1.00, 0.84, 0.50],   # Venus
    [0.22, 0.52, 1.00],   # Earth
    [1.00, 0.36, 0.16],   # Mars
    [1.00, 0.76, 0.50],   # Jupiter
    [0.96, 0.82, 0.50],   # Saturn
    [0.45, 0.92, 0.98],   # Uranus
    [0.22, 0.40, 1.00],   # Neptune
], dtype=np.float32)
TRAIL_COL = COL * 0.9 + 0.1

ALIGN_T = 21.8
ALIGN_ANGLE = math.radians(-28.0)  # world angle of the alignment ray


def fib_sphere(n, rng):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    p = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], 1)
    p += rng.normal(0, 0.012, p.shape)
    return p.astype(np.float32)


TOTAL_PARTICLES = (N_SUN + N_CORONA + N_AST + 8 * N_ORBIT_EACH + 8 * N_TRAIL_EACH
                   + N_RING + sum(PLANET_N))


def scale_budget(total):
    """Scale every particle group so the scene holds about `total` particles."""
    global N_SUN, N_CORONA, N_AST, N_ORBIT_EACH, N_TRAIL_EACH, N_RING, PLANET_N
    if total == TOTAL_PARTICLES:
        return
    s = max(total, 2000) / TOTAL_PARTICLES
    N_SUN = max(200, int(N_SUN * s))
    N_CORONA = max(100, int(N_CORONA * s))
    N_AST = max(200, int(N_AST * s))
    N_ORBIT_EACH = max(60, int(N_ORBIT_EACH * s))
    N_TRAIL_EACH = max(40, int(N_TRAIL_EACH * s))
    N_RING = max(100, int(N_RING * s))
    PLANET_N = [max(60, int(n * s)) for n in PLANET_N]


class Scene:
    def __init__(self, seed=5):
        rng = np.random.default_rng(seed)
        self.rng = rng
        # Sun body: dense ball, brighter toward center
        d = rng.normal(size=(N_SUN, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rr = rng.random(N_SUN) ** 0.55
        self.sun = (d * rr[:, None] * 0.56).astype(np.float32)
        self.sun_r = rr.astype(np.float32)
        # corona: wispy shell
        d = rng.normal(size=(N_CORONA, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cr = 0.62 + rng.exponential(0.22, N_CORONA)
        # flatten corona a bit toward the ecliptic for a solar-wind look
        d[:, 1] *= 0.55
        self.corona = (d * cr[:, None]).astype(np.float32)
        self.corona_r = cr.astype(np.float32)
        self.corona_ph = rng.uniform(0, 2 * np.pi, N_CORONA).astype(np.float32)

        # planets
        self.planets = []
        for k in range(8):
            p = fib_sphere(PLANET_N[k], rng)
            self.planets.append(p)

        # Saturn rings (local, equatorial plane tilted)
        rr = np.sqrt(rng.uniform(1.35 ** 2, 2.35 ** 2, N_RING))
        # Cassini-like gap
        gap = (rr > 1.92) & (rr < 2.02)
        rr[gap] = rng.uniform(1.35, 1.90, gap.sum())
        th = rng.uniform(0, 2 * np.pi, N_RING)
        ring = np.stack([rr * np.cos(th), rng.normal(0, 0.006, N_RING), rr * np.sin(th)], 1)
        tilt = math.radians(26.7)
        ct, st = math.cos(tilt), math.sin(tilt)
        Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        self.ring = (ring @ Rx.T).astype(np.float32)
        self.ring_r = rr.astype(np.float32)
        self.ring_shade = rng.uniform(0.7, 1.15, N_RING).astype(np.float32)

        # asteroid belt
        ar = rng.normal(6.05, 0.30, N_AST)
        ar = np.clip(ar, 5.55, 6.55)
        self.ast_r = ar.astype(np.float32)
        self.ast_a0 = rng.uniform(0, 2 * np.pi, N_AST).astype(np.float32)
        self.ast_y = rng.normal(0, 0.07, N_AST).astype(np.float32)
        self.ast_b = rng.uniform(0.35, 1.0, N_AST).astype(np.float32)
        self.ast_period = 88.0 * ((ar / 1.0) ** 1.05) * 2.2  # slower belt drift, artistic

        # orbit rings
        self.orb_a = []
        self.orb_r = []
        for k in range(8):
            a = (np.arange(N_ORBIT_EACH) + rng.uniform(0, 1, N_ORBIT_EACH)) / N_ORBIT_EACH * 2 * np.pi
            self.orb_a.append(a.astype(np.float32))
            self.orb_r.append((RAD[k] + rng.normal(0, 0.012, N_ORBIT_EACH)).astype(np.float32))

        # trail offsets (behind planet), denser near planet
        self.trail_u = []
        for k in range(8):
            u = rng.random(N_TRAIL_EACH) ** 1.6
            self.trail_u.append(u.astype(np.float32))

        # stars
        self.stars = rng.uniform([0, 0], [1080, 1040], (1500, 2)).astype(np.float32)
        self.sb = (rng.power(0.4, 1500) * 0.5 + 0.06).astype(np.float32)
        self.st = rng.uniform(0, 1, 1500).astype(np.float32)

        # phases so every planet sits on ALIGN_ANGLE at ALIGN_T
        self.days_end = float(self.sim_days(ALIGN_T))
        self.phase = ALIGN_ANGLE - 2 * np.pi * self.days_end / PERIOD

    @staticmethod
    def sim_days(t):
        t = np.asarray(t, dtype=np.float64)
        # slow before the drop, accelerating after, frozen once aligned
        pre = 9.0 * np.clip(t, 0, 6.6)
        dt = np.clip(t - 6.6, 0, ALIGN_T - 6.6)
        # accelerating: quadratic ramp
        post = 34.0 * dt + 9.5 * dt ** 2
        return pre + post

    def angles(self, t):
        days = float(self.sim_days(t))
        return self.phase + 2 * np.pi * days / PERIOD, days

    def planet_pos(self, t):
        ang, days = self.angles(t)
        pos = np.stack([RAD * np.cos(ang), np.zeros(8), RAD * np.sin(ang)], 1)
        return pos, ang, days




W, H = 1080, 1920
TOP_H = 1040
FPS = 30
DURATION = 25.0
DROP_T = 6.60

FONT_SANS_BOLD = "/usr/share/fonts/truetype/sand-box/custom/Open Sauce Sans/OpenSauceSans-Bold.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0 + 1e-9))
    return t * t * (3.0 - 2.0 * t)


def ease_in_out(x):
    t = clamp(x)
    return t * t * (3.0 - 2.0 * t)


def _box_blur_1d_axis0(arr, radius):
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pad = np.pad(arr, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    cs = np.cumsum(pad, axis=0, dtype=np.float32)
    cs = np.concatenate([np.zeros((1, arr.shape[1], arr.shape[2]), dtype=np.float32), cs], axis=0)
    return (cs[k:] - cs[:-k]) / float(k)


def _box_blur_1d_axis1(arr, radius):
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pad = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    cs = np.cumsum(pad, axis=1, dtype=np.float32)
    cs = np.concatenate([np.zeros((arr.shape[0], 1, arr.shape[2]), dtype=np.float32), cs], axis=1)
    return (cs[:, k:, :] - cs[:, :-k, :]) / float(k)


def gaussian_blur_float32(arr, radius, passes=3):
    out = arr
    for _ in range(passes):
        out = _box_blur_1d_axis0(out, radius)
        out = _box_blur_1d_axis1(out, radius)
    return out


def downsample_box(arr, factor):
    h, w, c = arr.shape
    nh, nw = h // factor, w // factor
    return arr[: nh * factor, : nw * factor].reshape(nh, factor, nw, factor, c).mean(axis=(1, 3))


def upsample_bilinear_float32(arr, target_h, target_w):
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


def splat_rgb(br, bg, bb, sx, sy, cr, cg, cb):
    h, w = br.shape
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    fx = sx - ix
    fy = sy - iy
    valid = (ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)
    if not np.any(valid):
        return
    ix, iy, fx, fy = ix[valid], iy[valid], fx[valid], fy[valid]
    cr, cg, cb = cr[valid], cg[valid], cb[valid]
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    np.add.at(br, (iy, ix), cr * w00)
    np.add.at(bg, (iy, ix), cg * w00)
    np.add.at(bb, (iy, ix), cb * w00)
    np.add.at(br, (iy, ix + 1), cr * w10)
    np.add.at(bg, (iy, ix + 1), cg * w10)
    np.add.at(bb, (iy, ix + 1), cb * w10)
    np.add.at(br, (iy + 1, ix), cr * w01)
    np.add.at(bg, (iy + 1, ix), cg * w01)
    np.add.at(bb, (iy + 1, ix), cb * w01)
    np.add.at(br, (iy + 1, ix + 1), cr * w11)
    np.add.at(bg, (iy + 1, ix + 1), cg * w11)
    np.add.at(bb, (iy + 1, ix + 1), cb * w11)


YAW_END = 0.0  # alignment ray runs toward the upper right, fully inside the frame


def camera_params(t):
    # Close hero on the Sun before the drop; on the drop the camera swoops out to Neptune.
    pull = ease_in_out((t - DROP_T) / 4.6) if t >= DROP_T else 0.0
    # slight continued drift outward after the reveal
    pull2 = smoothstep(DROP_T + 4.6, DURATION, t) if t > DROP_T + 4.6 else 0.0
    view_r = 11.4 + (22.4 - 11.4) * pull + 0.2 * pull2
    yaw_drop = 0.55 + 0.045 * DROP_T
    if t < DROP_T:
        yaw = 0.55 + 0.045 * t
        pitch = 0.92
    else:
        dt = t - DROP_T
        # sweep while pulling back, then settle so the alignment ray runs lower-left to upper-right? 
        settle = ease_in_out((t - 12.0) / 7.5)
        yaw = yaw_drop + 0.55 * (1.0 - settle) * smoothstep(DROP_T, 12.0, t) + (YAW_END - yaw_drop) * settle
        pitch = 0.92 - 0.30 * pull + 0.03 * math.sin(dt * 0.35) * (1.0 - settle)
    # rotate so the alignment ray reads nicely near the end
    return view_r, yaw, pitch, pull


def view_matrix(yaw, pitch):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return Rp @ Ry


def project(P, R, dist, f, cx, cy):
    c = P @ R.T
    z = c[:, 2] + dist
    sx = cx + f * c[:, 0] / z
    sy = cy - f * c[:, 1] / z
    return sx, sy, z, c


def shade_sphere(local, center, cam_pos, base_col, size):
    # local: unit sphere points; light from the Sun (origin)
    n = local / (np.linalg.norm(local, axis=1, keepdims=True) + 1e-6)
    L = -center / (np.linalg.norm(center) + 1e-6)
    lam = np.clip(n @ L, 0.0, 1.0)
    V = cam_pos - center
    V = V / (np.linalg.norm(V) + 1e-6)
    ndv = np.clip(n @ V, 0.0, 1.0)
    # lit hemisphere + rim
    light = 0.18 + 0.95 * lam ** 0.8
    rim = (1.0 - ndv) ** 3 * 0.35
    col = base_col[None, :] * (light + rim)[:, None]
    # slight specular
    H = L + V
    H = H / (np.linalg.norm(H) + 1e-6)
    spec = np.clip(n @ H, 0, 1) ** 18 * 0.55 * lam
    col = col + spec[:, None]
    return col.astype(np.float32)


def render_top_panel(t, scene, beat, fonts, width=W, height=TOP_H, draw_hook=True, draw_labels=True):
    br = np.zeros((height, width), np.float32)
    bg = np.zeros((height, width), np.float32)
    bb = np.zeros((height, width), np.float32)

    st_xy = scene.stars.copy()
    st_xy[:, 0] = (st_xy[:, 0] * (width / W) - t * 2.2) % width
    st_xy[:, 1] = st_xy[:, 1] * (height / TOP_H)
    sb = scene.sb
    tint = scene.st
    splat_rgb(br, bg, bb, st_xy[:, 0], st_xy[:, 1], sb * (0.7 + 0.3 * tint), sb * 0.85, sb * (1.1 - 0.2 * tint))

    view_r, yaw, pitch, pull = camera_params(t)
    R = view_matrix(yaw, pitch)
    dist = 26.0
    # frame: view_r world units should span ~0.46 of width
    f = width * 0.46 * dist / view_r
    cx = width * 0.5
    cy = height * 0.50
    cam_pos = R.T @ np.array([0.0, 0.0, -dist], np.float32)  # camera position in world (approx)
    # better camera position: inverse rotation of (0,0,-dist)
    cam_pos = np.linalg.inv(R) @ np.array([0.0, 0.0, -dist], np.float32)

    drop_vis = ease_in_out((t - DROP_T) / 0.5) if t >= DROP_T else 0.0
    drop_flash = math.exp(-((t - DROP_T) / 0.28) ** 2) if t >= DROP_T - 0.05 else 0.0
    align = smoothstep(ALIGN_T - 0.9, ALIGN_T, t)
    pulse = 1.0 + 0.22 * beat * drop_vis + 0.55 * drop_flash

    ppos, ang, days = scene.planet_pos(t)

    # ---- orbit rings ----
    for k in range(8):
        a = scene.orb_a[k]
        rr = scene.orb_r[k]
        P = np.stack([rr * np.cos(a), np.zeros_like(a), rr * np.sin(a)], 1).astype(np.float32)
        sx, sy, z, _ = project(P, R, dist, f, cx, cy)
        # inner orbits brighter early; all visible after pullback
        base = 0.055 if k < 4 else 0.040
        vis = 1.0 if k < 4 else (0.25 + 0.75 * pull)
        g = base * vis * (1.0 + 0.5 * align) * pulse
        col = COL[k] * 0.55 + 0.45
        splat_rgb(br, bg, bb, sx, sy,
                  np.full(len(a), col[0] * g, np.float32),
                  np.full(len(a), col[1] * g, np.float32),
                  np.full(len(a), col[2] * g, np.float32))

    # ---- trails behind planets ----
    for k in range(8):
        u = scene.trail_u[k]
        span = math.radians(55 if k < 4 else 38)
        a = ang[k] - u * span
        rr = RAD[k]
        P = np.stack([rr * np.cos(a), np.zeros_like(a), rr * np.sin(a)], 1).astype(np.float32)
        sx, sy, z, _ = project(P, R, dist, f, cx, cy)
        fade = (1.0 - u) ** 1.3
        vis = 1.0 if k < 4 else (0.35 + 0.65 * pull)
        g = 0.16 * fade * vis * pulse * (1.0 + 0.6 * align)
        col = COL[k]
        splat_rgb(br, bg, bb, sx, sy, col[0] * g, col[1] * g, col[2] * g)

    # ---- asteroid belt ----
    aa = scene.ast_a0 + 2 * np.pi * days / scene.ast_period
    P = np.stack([scene.ast_r * np.cos(aa), scene.ast_y, scene.ast_r * np.sin(aa)], 1).astype(np.float32)
    sx, sy, z, _ = project(P, R, dist, f, cx, cy)
    g = 0.075 * scene.ast_b * (0.85 + 0.15 * pulse)
    splat_rgb(br, bg, bb, sx, sy, g * 0.85, g * 0.72, g * 0.55)

    # ---- Sun ----
    spin = t * 0.15
    cs, sn = math.cos(spin), math.sin(spin)
    Rs = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]], np.float32)
    sun = scene.sun @ Rs.T
    sx, sy, z, _ = project(sun, R, dist, f, cx, cy)
    core = 1.0 - scene.sun_r
    g = (0.42 + 0.75 * core ** 1.5) * (1.0 + 0.12 * beat) * (1.0 + 0.35 * drop_flash)
    splat_rgb(br, bg, bb, sx, sy, g * 1.25, g * 0.95, g * 0.45)

    cor = scene.corona.copy()
    wob = 1.0 + 0.04 * np.sin(scene.corona_ph + t * 2.0)
    cor = cor * wob[:, None]
    sx, sy, z, _ = project(cor, R, dist, f, cx, cy)
    fade = np.exp(-(scene.corona_r - 0.62) / 0.28)
    g = 0.16 * fade * (1.0 + 0.2 * beat) * (1.0 + 0.5 * drop_flash)
    splat_rgb(br, bg, bb, sx, sy, g * 1.3, g * 0.85, g * 0.30)

    # ---- planets ----
    label_pts = []
    for k in range(8):
        local = scene.planets[k]
        world = local * SIZE[k] + ppos[k]
        sx, sy, z, c = project(world, R, dist, f, cx, cy)
        col = shade_sphere(local, ppos[k], cam_pos, COL[k], SIZE[k])
        # brightness: keep planets readable when small
        px_r = f * SIZE[k] / dist
        dens = max(1.0, (6.0 / max(px_r, 1.0)) ** 0.0)
        g = 0.85 * pulse * dens
        # Jupiter bands
        if k == 4:
            band = 0.82 + 0.18 * np.sin(local[:, 1] * 22.0)
            col = col * band[:, None]
            col[:, 0] *= 1.05
        if k == 2:
            # earth: add green patches
            land = (np.sin(local[:, 0] * 9 + 1.3) * np.sin(local[:, 2] * 7) > 0.25) & (np.abs(local[:, 1]) < 0.8)
            col = col.copy()
            col[land, 0] = col[land, 0] * 0.5 + 0.15
            col[land, 1] = col[land, 1] * 0.8 + 0.45
            col[land, 2] = col[land, 2] * 0.45
        splat_rgb(br, bg, bb, sx, sy, col[:, 0] * g, col[:, 1] * g, col[:, 2] * g)
        # planet glow core
        cc = ppos[k] @ R.T
        zc = cc[2] + dist
        px = cx + f * cc[0] / zc
        py = cy - f * cc[1] / zc
        label_pts.append((px, py, px_r))
        glow = 0.10 * pulse * (1.0 + 0.6 * align)
        for ox, oy, mw in [(0, 0, 1.6), (1.2, 0, 0.7), (-1.2, 0, 0.7), (0, 1.2, 0.7), (0, -1.2, 0.7)]:
            splat_rgb(br, bg, bb, np.array([px + ox], np.float32), np.array([py + oy], np.float32),
                      np.array([COL[k, 0] * glow * mw], np.float32),
                      np.array([COL[k, 1] * glow * mw], np.float32),
                      np.array([COL[k, 2] * glow * mw], np.float32))

        if k == 5:
            ring = scene.ring * SIZE[k] + ppos[k]
            sx, sy, z, _ = project(ring, R, dist, f, cx, cy)
            g = 0.42 * scene.ring_shade * pulse * (1 + 0.3 * align)
            splat_rgb(br, bg, bb, sx, sy, g * 1.05, g * 0.88, g * 0.55)

    # alignment beam
    if align > 0.02:
        u = np.linspace(0.0, 1.08, 2600)
        rr = u * RAD[7] * 1.05
        P = np.stack([rr * np.cos(ALIGN_ANGLE), np.zeros_like(rr), rr * np.sin(ALIGN_ANGLE)], 1).astype(np.float32)
        # thicken beam slightly
        off = np.linspace(-0.03, 0.03, 3)
        for o in off:
            nx, nz = -math.sin(ALIGN_ANGLE), math.cos(ALIGN_ANGLE)
            Q = P + np.array([nx * o, 0, nz * o], np.float32)
            sx, sy, z, _ = project(Q, R, dist, f, cx, cy)
            g = 0.045 * align * (0.7 + 0.3 * beat)
            splat_rgb(br, bg, bb, sx, sy, np.full(len(sx), g * 1.0, np.float32), np.full(len(sx), g * 0.9, np.float32), np.full(len(sx), g * 0.55, np.float32))

    hdr = np.stack([br, bg, bb], axis=2)
    b1 = upsample_bilinear_float32(gaussian_blur_float32(downsample_box(hdr, 2), 4, passes=3), height, width)
    b2 = upsample_bilinear_float32(gaussian_blur_float32(downsample_box(hdr, 4), 8, passes=3), height, width)
    b3 = upsample_bilinear_float32(gaussian_blur_float32(downsample_box(hdr, 8), 10, passes=3), height, width)
    bloom_boost = 1.0 + 0.25 * beat * drop_vis + 0.45 * drop_flash + 0.25 * align
    hdr = hdr + (0.62 * b1 + 0.42 * b2 + 0.30 * b3) * bloom_boost

    x = np.maximum(0.0, hdr * 1.12)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    rgb = np.clip(np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.15) * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    if draw_labels:
        a0 = np.array([[0.0, 0.0, 0.0], [math.cos(ALIGN_ANGLE), 0.0, math.sin(ALIGN_ANGLE)]], np.float32)
        ax, ay, _, _ = project(a0, R, dist, f, cx, cy)
        dv = np.array([ax[1] - ax[0], ay[1] - ay[0]], np.float32)
        dv = dv / (np.linalg.norm(dv) + 1e-6)
        img = draw_planet_labels(img, t, label_pts, pull, align, width, height, align_dir=(float(dv[0]), float(dv[1])), sun_xy=(cx, cy, f * 0.62 / dist * 1.45))

    if draw_hook and t < 6.3:
        alpha = 1.0
        if t < 0.30:
            alpha = smoothstep(0.0, 0.30, t)
        elif t > 5.3:
            alpha = 1.0 - smoothstep(5.3, 6.3, t)
        if alpha > 0.02:
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            hook_text = "3D Solar System in Python"
            sub_text = "180,000 particles  |  8 planets"
            tb = od.textbbox((0, 0), hook_text, font=fonts["hook"])
            tw = tb[2] - tb[0]
            sbx = od.textbbox((0, 0), sub_text, font=fonts["hook_sub"])
            sw = sbx[2] - sbx[0]
            a_int = int(255 * alpha)
            box_w = max(tw, sw) + 56
            bx0 = (width - box_w) // 2
            od.rounded_rectangle([bx0, 48, bx0 + box_w, 154], radius=18, fill=(6, 10, 18, int(175 * alpha)), outline=(255, 196, 90, int(120 * alpha)), width=2)
            od.text(((width - tw) // 2, 58), hook_text, font=fonts["hook"], fill=(242, 248, 255, a_int))
            od.text(((width - sw) // 2, 114), sub_text, font=fonts["hook_sub"], fill=(255, 206, 110, a_int))
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    if align > 0.75 and draw_labels:
        alpha = align
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        txt = "PLANET ALIGNMENT"
        font = fonts["align"]
        tb = od.textbbox((0, 0), txt, font=font)
        tw = tb[2] - tb[0]
        a_int = int(255 * alpha)
        bx0 = (width - tw) // 2 - 28
        od.rounded_rectangle([bx0, height - 92, bx0 + tw + 56, height - 34], radius=14, fill=(8, 8, 16, int(170 * alpha)), outline=(255, 200, 90, int(160 * alpha)), width=2)
        od.text(((width - tw) // 2, height - 84), txt, font=font, fill=(255, 226, 150, a_int))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return img


def _overlaps(a, b, pad=4):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def _label_pill(od, lx, ly, tw, th, alpha):
    od.rounded_rectangle([lx - 6, ly - 3, lx + tw + 6, ly + th + 2], radius=6,
                         fill=(4, 6, 12, int(150 * alpha)))


def draw_planet_labels(img, t, label_pts, pull, align, width, height, align_dir=None, sun_xy=None):
    # labels appear as the camera pulls back
    show = smoothstep(DROP_T + 1.2, DROP_T + 2.6, t)
    if show < 0.05:
        return img
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    font = ImageFont.truetype(FONT_MONO_BOLD, 20)
    a_int = int(240 * show)
    placed = []
    if align > 0.15:
        placed.append((width * 0.5 - 190, height - 100, width * 0.5 + 190, height - 26))

    if align > 0.35 and align_dir is not None:
        # stagger labels perpendicular to the alignment ray, alternating sides
        dx, dy = align_dir
        nx, ny = -dy, dx
        if ny > 0:
            nx, ny = -nx, -ny  # first side is the upper side
        for i, k in enumerate(range(8)):
            px, py, pr = label_pts[k]
            name = NAMES[k]
            tw = od.textlength(name, font=font)
            th = 22
            side = 1 if i % 2 == 0 else -1
            for extra in (0, 26, 52, 78):
                off = pr + 30 + extra
                cx_l = px + side * nx * off
                cy_l = py + side * ny * off
                lx = cx_l - tw / 2
                ly = cy_l - th / 2
                if lx < 14 or lx + tw > width - 14 or ly < 16 or ly + th > height - 16:
                    continue
                box = (lx - 6, ly - 3, lx + tw + 6, ly + th + 2)
                if any(_overlaps(box, b) for b in placed):
                    continue
                placed.append(box)
                # leader line from planet edge toward label
                ex = px + side * nx * (pr + 6)
                ey = py + side * ny * (pr + 6)
                od.line([(ex, ey), (cx_l - side * nx * 14, cy_l - side * ny * 14)], fill=(200, 210, 230, int(120 * show * align)), width=1)
                _label_pill(od, lx, ly, tw, th, show)
                od.text((lx, ly), name, font=font, fill=(236, 242, 250, a_int))
                break
        return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    if sun_xy is not None:
        cx_sun, cy_sun, sun_r_px = sun_xy
        placed.append((cx_sun - sun_r_px, cy_sun - sun_r_px, cx_sun + sun_r_px, cy_sun + sun_r_px))
    order = list(range(len(label_pts)))[::-1]
    for k in order:
        px, py, pr = label_pts[k]
        name = NAMES[k]
        tw = od.textlength(name, font=font)
        th = 22
        gap = pr + 12
        candidates = []
        for dist_mul in (1.0, 1.8, 2.7, 3.6):
            g = gap * dist_mul + 8 * (dist_mul - 1)
            candidates += [
                (px - tw / 2, py - g - th),
                (px - tw / 2, py + g),
                (px + g, py - th / 2),
                (px - g - tw, py - th / 2),
                (px + g * 0.7, py - g - th),
                (px - g * 0.7 - tw, py - g - th),
                (px + g * 0.7, py + g),
                (px - g * 0.7 - tw, py + g),
            ]
        chosen = None
        for lx, ly in candidates:
            if lx < 14 or lx + tw > width - 14 or ly < 16 or ly + th > height - 16:
                continue
            box = (lx - 6, ly - 3, lx + tw + 6, ly + th + 2)
            if any(_overlaps(box, b) for b in placed):
                continue
            hit = False
            for j, (qx, qy, qr) in enumerate(label_pts):
                pb = (qx - qr - 3, qy - qr - 3, qx + qr + 3, qy + qr + 3)
                if _overlaps(box, pb, pad=2):
                    hit = True
                    break
            if hit:
                continue
            chosen = (lx, ly)
            break
        if chosen is None:
            lx = min(max(px - tw / 2, 14), width - tw - 14)
            ly = min(max(py - pr - 32, 16), height - 40)
            chosen = (lx, ly)
        lx, ly = chosen
        placed.append((lx - 6, ly - 3, lx + tw + 6, ly + th + 2))
        _label_pill(od, lx, ly, tw, th, show)
        od.text((lx, ly), name, font=font, fill=(236, 242, 250, a_int))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def load_fonts():
    return {
        "hook": ImageFont.truetype(FONT_SANS_BOLD, 50),
        "hook_sub": ImageFont.truetype(FONT_MONO_BOLD, 24),
        "align": ImageFont.truetype(FONT_SANS_BOLD, 30),
        "thumb_big": ImageFont.truetype(FONT_SANS_BOLD, 78),
        "thumb_sub": ImageFont.truetype(FONT_MONO_BOLD, 32),
    }

def _font(size, mono=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if mono else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSansMono-Bold.ttf" if mono else "DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_fonts(scale=1.0):
    return {
        "hook": _font(int(50 * scale)),
        "hook_sub": _font(int(24 * scale), mono=True),
        "align": _font(int(30 * scale)),
        "thumb_big": _font(int(78 * scale)),
        "thumb_sub": _font(int(32 * scale), mono=True),
    }


def render_frame(t, scene, fonts, width, height, labels=True, titles=True):
    return render_top_panel(t, scene, 0.0, fonts, width=width, height=height,
                            draw_hook=titles, draw_labels=labels)


def main():
    parser = argparse.ArgumentParser(description="3D Solar System Simulation in Python")
    parser.add_argument("--particles", type=int, default=180000, help="Number of particles (default 180000)")
    parser.add_argument("--out", default="solar_system_3d.png", help="Output PNG path")
    parser.add_argument("--time", type=float, default=23.0, help="Timeline moment in seconds for the PNG (0 to 25)")
    parser.add_argument("--video", default=None, help="Optional output MP4 path (requires ffmpeg)")
    parser.add_argument("--seconds", type=float, default=25.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate")
    parser.add_argument("--width", type=int, default=1080, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=1080, help="Output height in pixels")
    parser.add_argument("--no-labels", action="store_true", help="Hide planet name labels")
    parser.add_argument("--no-titles", action="store_true", help="Hide the title and alignment captions")
    args = parser.parse_args()

    scale_budget(args.particles)
    scene = Scene()
    fonts = load_fonts(args.width / 1080.0)
    labels = not args.no_labels
    titles = not args.no_titles

    if args.video:
        n = int(round(args.seconds * args.fps))
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n):
            # map the output duration onto the 25-second choreography
            t = (i / args.fps) * (DURATION / args.seconds)
            frame = render_frame(t, scene, fonts, args.width, args.height, labels, titles)
            proc.stdin.write(frame.tobytes())
            if (i + 1) % 30 == 0 or i == n - 1:
                print(f"frame {i + 1}/{n}", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            sys.exit("ffmpeg failed")
        print(f"saved {args.video}")
    else:
        img = render_frame(args.time, scene, fonts, args.width, args.height, labels, titles)
        img.save(args.out)
        print(f"saved {args.out}  (simulated day {int(scene.sim_days(args.time)):,})")


if __name__ == "__main__":
    main()
