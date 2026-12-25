#!/usr/bin/env python3
"""
3D Moon Formation Simulation in Python
=====================================
Featured on: Code Crunch (@codecrunch98)
Short Title: 3D Moon Formation Simulation in Python (200,000 Particles) #python

What it does
------------
Simulates the Giant Impact Hypothesis, the leading explanation for how the Moon
formed, in 3D with 200,000 glowing particles, rendered in pure Python
(NumPy + Pillow):
  - The early Earth is a glowing blue sphere with molten magma patches
    (140,000 particles); Theia, a Mars-sized protoplanet, is a molten
    orange-gold sphere (60,000 particles)
  - Theia falls toward Earth under mutual gravity on an oblique path and
    strikes it off-center
  - The impact strips Theia apart and blasts mantle material off Earth:
    about 57,000 debris particles are launched onto bound orbits
  - Gravity pulls the debris into a glowing accretion ring around Earth while
    the disk settles toward the orbital plane
  - A moonlet seed forms inside the ring and gravitationally accretes nearby
    debris, growing into a bright Moon that keeps orbiting Earth
  - Solid bodies are drawn with a depth buffer and Lambert shading; debris is
    drawn with additive light and 3-pass float32 HDR bloom, then ACES filmic
    tone mapping
  - Smooth 3D perspective camera orbit over a deep-space starfield

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a high-res PNG of the debris ring and newborn Moon (default: moon_formation_3d.png)
  python3 moon_formation_3d.py

  # Render a 16-second 30 fps MP4 of the approach, impact and Moon formation (requires ffmpeg)
  python3 moon_formation_3d.py --video moon_formation_3d.mp4 --seconds 16 --fps 30

  # Change the particle count
  python3 moon_formation_3d.py --particles 100000
"""
import argparse
import math
import subprocess
import numpy as np
from PIL import Image

G = 1.0
ME = 1.0
RE = 1.0
RT = 0.53
MT = 0.12
DT = 0.004


def ball_points(rng, n, R, surf_frac=0.62):
    """Points filling a sphere, with most of them on the surface for a solid look."""
    ns = int(n * surf_frac)
    nv = n - ns
    u = rng.normal(size=(ns, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    ps = u * R * rng.uniform(0.965, 1.0, ns)[:, None]
    v = rng.normal(size=(nv, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    pv = v * R * 0.965 * rng.random(nv)[:, None] ** (1 / 3)
    return np.concatenate([ps, pv])


def rotz(p, a):
    c, s = math.cos(a), math.sin(a)
    out = p.copy()
    out[:, 0] = c * p[:, 0] - s * p[:, 1]
    out[:, 1] = s * p[:, 0] + c * p[:, 1]
    return out


class MoonFormation:
    """Early Earth + Theia giant impact, debris disk and Moon accretion.

    Particle states: 0 = bound to Earth, 1 = bound to Theia, 2 = debris, 3 = Moon.
    """

    def __init__(self, particles=200000, seed=5):
        rng = np.random.default_rng(seed)
        self.rng = rng
        n_t = int(particles * 0.30)
        n_e = particles - n_t
        pe = ball_points(rng, n_e, RE)
        pt = ball_points(rng, n_t, RT)
        self.body = np.concatenate([np.zeros(n_e, np.int8), np.ones(n_t, np.int8)])
        self.loc = np.concatenate([pe, pt])
        self.loc0 = self.loc.copy()
        self.locE = self.loc.copy()

        d0, ang, b = 4.3, math.radians(22), 0.55
        T0 = np.array([d0 * math.cos(ang), d0 * math.sin(ang), 0.0])
        dirn = -T0 / np.linalg.norm(T0)
        perp = np.array([-dirn[1], dirn[0], 0.0])
        self.cT = T0 + perp * b
        self.cE = np.zeros(3)
        v_t = dirn * 1.15
        self.vE = -v_t * MT / (ME + MT)
        self.vT = v_t * ME / (ME + MT)
        self.pos = np.concatenate([pe, pt + self.cT])
        self.vel = np.zeros_like(self.pos)
        self.state = np.where(self.body == 1, 1, 0).astype(np.int8)
        self.heat = np.zeros(len(self.pos), np.float32)
        self.tint = rng.uniform(0.85, 1.15, len(self.pos)).astype(np.float32)
        self.spinE, self.spinT = 0.35, -0.5
        self.t = 0.0
        self.impacted = False
        self.t_imp = None
        self.moon_c = None
        self.moon_v = None
        self.moon_loc = np.zeros((0, 3))

    def step(self, n=1):
        for _ in range(n):
            self._step()

    def _step(self):
        rng = self.rng
        t = self.t
        if not self.impacted:
            d = self.cT - self.cE
            r = np.linalg.norm(d)
            f = G * d / r ** 3
            self.vE = self.vE + f * MT * DT
            self.vT = self.vT - f * ME * DT
            self.cE = self.cE + self.vE * DT
            self.cT = self.cT + self.vT * DT
            bE = self.state == 0
            bT = self.state == 1
            self.pos[bE] = rotz(self.locE[bE], self.spinE * t) + self.cE
            self.pos[bT] = rotz(self.loc[bT], self.spinT * t) + self.cT
            if r < (RE + RT) * 0.96:
                self._impact()
        else:
            self._evolve()
        self.t += DT

    def _impact(self):
        rng = self.rng
        self.impacted = True
        self.t_imp = self.t
        n_imp = (self.cT - self.cE) / np.linalg.norm(self.cT - self.cE)
        rr = rng.random(len(self.pos))
        isT = self.body == 1
        debT = isT & (rr < 0.78)
        mergeT = isT & ~debT
        rel = self.pos - self.cE
        cosang = rel @ n_imp / (np.linalg.norm(rel, axis=1) + 1e-9)
        rad = np.linalg.norm(rel, axis=1)
        debE = (self.body == 0) & (cosang > 0.15) & (rad > 0.55) & (rr < 0.50)
        self.state[debT | debE] = 2
        # Theia material that merges with Earth settles onto Earth's surface
        mi = np.where(mergeT)[0]
        self.state[mi] = 0
        u = rng.normal(size=(len(mi), 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u = u * 0.6 + n_imp * 0.8
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        self.locE[mi] = u * RE * rng.uniform(0.9, 1.0, len(mi))[:, None]
        # launch debris on bound orbits (below escape velocity)
        di = np.where(self.state == 2)[0]
        k = len(di)
        relp = self.pos[di] - self.cE
        r_ = np.linalg.norm(relp, axis=1)
        rhat = relp / r_[:, None]
        that = np.stack([-rhat[:, 1], rhat[:, 0], np.zeros(k)], axis=1)
        that /= np.linalg.norm(that, axis=1, keepdims=True) + 1e-9
        vesc = np.sqrt(2 * G * ME / np.maximum(r_, 0.8))
        v = that * (vesc * rng.uniform(0.50, 0.70, k))[:, None] + rhat * (vesc * rng.uniform(0.05, 0.42, k))[:, None]
        v[:, 2] += rng.normal(0, 0.05, k)
        self.vel[di] = v + self.vE
        self.heat[di] = 1.0
        self.heat[(self.state == 0) & (cosang > 0.2)] = 0.8

    def _evolve(self):
        rng = self.rng
        tau = self.t - self.t_imp
        di = np.where(self.state == 2)[0]
        rel = self.pos[di] - self.cE
        r2 = np.sum(rel * rel, axis=1) + 0.04 ** 2
        acc = -G * ME * rel / r2[:, None] ** 1.5
        if self.moon_c is not None:
            rm = self.moon_c - self.pos[di]
            r2m = np.sum(rm * rm, axis=1) + 0.10 ** 2
            acc += G * 0.02 * rm / r2m[:, None] ** 1.5
        self.vel[di] += acc * DT
        self.vel[di, 2] *= math.exp(-DT * 0.35)  # disk settling
        self.pos[di] += self.vel[di] * DT
        # debris that falls back is absorbed by Earth
        rr_ = np.linalg.norm(self.pos[di] - self.cE, axis=1)
        fall = rr_ < RE * 0.94
        if fall.any():
            fi = di[fall]
            self.state[fi] = 0
            u = self.pos[fi] - self.cE
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
            self.locE[fi] = rotz(u * RE * 0.99, -self.spinE * self.t)
        bE = self.state == 0
        self.pos[bE] = rotz(self.locE[bE], self.spinE * self.t) + self.cE

        # moonlet seed: densest angular patch of the debris ring
        if tau > 4.2 and self.moon_c is None:
            dd = self.state == 2
            relp = self.pos[dd] - self.cE
            rad = np.linalg.norm(relp, axis=1)
            cand = (rad > 2.0) & (rad < 3.4)
            if cand.sum() > 200:
                ids = np.where(dd)[0][cand]
                angp = np.arctan2(relp[cand, 1], relp[cand, 0])
                hist, edges = np.histogram(angp, bins=48, range=(-np.pi, np.pi))
                bsel = int(np.argmax(hist))
                a0 = 0.5 * (edges[bsel] + edges[bsel + 1])
                sel = np.abs(np.angle(np.exp(1j * (angp - a0)))) < 0.22
                self.moon_c = self.pos[ids[sel]].mean(0)
                mv = self.vel[ids[sel]].mean(0)
                rm = self.moon_c - self.cE
                rmoon = np.linalg.norm(rm)
                rh = rm / rmoon
                th = np.array([-rh[1], rh[0], 0.0])
                if np.dot(mv, th) < 0:
                    th = -th
                self.moon_v = th * math.sqrt(G * ME / rmoon) + rh * np.dot(mv, rh) * 0.2
        if self.moon_c is not None:
            rm = self.moon_c - self.cE
            self.moon_v = self.moon_v - G * ME * rm / (np.dot(rm, rm) + 0.04 ** 2) ** 1.5 * DT
            self.moon_c = self.moon_c + self.moon_v * DT
            ids = np.where(self.state == 2)[0]
            dist = np.linalg.norm(self.pos[ids] - self.moon_c, axis=1)
            k_m = int((self.state == 3).sum())
            Rmoon = 0.12 + 0.22 * (k_m / 25000) ** (1 / 3)
            grab_r = Rmoon + 0.22 + 0.25 * min(1.0, (tau - 4.2) / 6.0)
            gi = ids[dist < grab_r]
            if len(gi) > 60:
                gi = gi[np.argsort(dist[dist < grab_r])[:60]]
            self.state[gi] = 3
        mm = np.where(self.state == 3)[0]
        if len(mm):
            k_m = len(mm)
            Rmoon = 0.12 + 0.22 * (k_m / 25000) ** (1 / 3)
            if len(self.moon_loc) != k_m:
                self.moon_loc = ball_points(rng, k_m, Rmoon, 0.6)
            self.pos[mm] = rotz(self.moon_loc, 0.6 * self.t) + self.moon_c
        self.heat *= math.exp(-DT * 0.10)

    def counts(self):
        return {name: int((self.state == k).sum()) for k, name in enumerate(["earth", "theia", "debris", "moon"])}


# ---------------------------------------------------------------- rendering

def _box_blur_1d(arr, radius, axis):
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pw = [(0, 0)] * arr.ndim
    pw[axis] = (radius, radius)
    pad = np.pad(arr, pw, mode="edge")
    cs = np.cumsum(pad, axis=axis, dtype=np.float32)
    z = list(arr.shape)
    z[axis] = 1
    cs = np.concatenate([np.zeros(z, dtype=np.float32), cs], axis=axis)
    if axis == 0:
        return (cs[k:] - cs[:-k]) / float(k)
    return (cs[:, k:] - cs[:, :-k]) / float(k)


def gaussian_blur(arr, radius, passes=3):
    for _ in range(passes):
        arr = _box_blur_1d(_box_blur_1d(arr, radius, 0), radius, 1)
    return arr


def downsample(arr, factor):
    h, w, c = arr.shape
    nh, nw = h // factor, w // factor
    return arr[: nh * factor, : nw * factor].reshape(nh, factor, nw, factor, c).mean(axis=(1, 3))


def upsample(arr, th, tw):
    sh, sw, _ = arr.shape
    y = np.linspace(0, sh - 1, th, dtype=np.float32)
    x = np.linspace(0, sw - 1, tw, dtype=np.float32)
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


LIGHT = np.array([-0.45, 0.55, -0.70], np.float32)
LIGHT /= np.linalg.norm(LIGHT)
_STARS = {}


def render(sim, width=1080, height=1080, yaw=0.0, pitch=0.4):
    pos = sim.pos.astype(np.float32)
    st = sim.state
    heat = sim.heat
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)

    rel = pos - sim.cE
    if not sim.impacted:
        center = (sim.cT - sim.cE) * 0.35
        ext = max(3.0, 0.5 * np.linalg.norm(sim.cT - sim.cE) + 1.35)
    else:
        center = np.zeros(3)
        deb = st >= 2
        rr = np.linalg.norm(rel[deb], axis=1) if deb.any() else np.array([3.0])
        ext = min(max(3.2, float(np.percentile(rr, 97.5)) * 1.08 + 0.3), 5.2)
    rc = (rel - center) @ R.T
    dist = 16.0
    z = rc[:, 2] + dist
    f = width * 0.44 * dist / ext
    cx, cy_ = width * 0.5, height * 0.5
    sx = cx + f * rc[:, 0] / z
    syy = cy_ - f * rc[:, 1] / z

    img = np.zeros((height, width, 3), np.float32)
    key = (width, height)
    if key not in _STARS:
        rng = np.random.default_rng(11)
        n = int(1500 * width * height / (1080 * 1080))
        _STARS[key] = (rng.uniform([0, 0], [width, height], (n, 2)), (rng.power(0.4, n) * 0.55 + 0.08).astype(np.float32))
    stars, sb = _STARS[key]
    splat([img[:, :, 0], img[:, :, 1], img[:, :, 2]], stars[:, 0], stars[:, 1], sb * 0.85, sb * 0.85, sb)

    col = np.zeros((len(pos), 3), np.float32)
    e_ids = np.where(st == 0)[0]
    t_ids = np.where(st == 1)[0]
    m_ids = np.where(st == 3)[0]
    if len(e_ids):
        nl = pos[e_ids] - sim.cE
        nl /= np.linalg.norm(nl, axis=1, keepdims=True) + 1e-6
        nc = nl @ R.T
        sh = 0.22 + 0.95 * np.clip(nc @ LIGHT, 0, 1)
        l0 = sim.loc0[e_ids]
        m = (np.sin(l0[:, 0] * 9.0 + 1.3) * np.sin(l0[:, 1] * 8.0 - 0.7) * np.sin(l0[:, 2] * 10.0 + 2.1)
             + 0.5 * np.sin(l0[:, 0] * 17.0 - l0[:, 1] * 13.0))
        magma = np.clip((m - 0.55) / 0.5, 0, 1)
        magma = magma * magma * (3 - 2 * magma)
        base = np.stack([0.16 + 0.95 * magma, 0.42 + 0.10 * magma, 1.00 - 0.70 * magma], axis=1)
        hot = heat[e_ids][:, None]
        base = base * (1 - 0.6 * hot) + np.array([1.25, 0.55, 0.15]) * 0.9 * hot
        limb = np.clip(1.0 - np.abs(nc[:, 2]), 0, 1) ** 3
        col[e_ids] = (base * sh[:, None] * 0.95 + limb[:, None] * np.array([0.25, 0.45, 0.9]) * 0.6) * sim.tint[e_ids][:, None]
    if len(t_ids):
        nl = pos[t_ids] - sim.cT
        nl /= np.linalg.norm(nl, axis=1, keepdims=True) + 1e-6
        nc = nl @ R.T
        sh = 0.22 + 0.95 * np.clip(nc @ LIGHT, 0, 1)
        l0 = sim.loc0[t_ids]
        m = np.sin(l0[:, 0] * 16.0) * np.sin(l0[:, 1] * 15.0 + 1.0) * np.sin(l0[:, 2] * 14.0)
        hot = np.clip((m + 0.2) / 1.0, 0, 1)
        base = np.stack([1.15 + 0.1 * hot, 0.42 + 0.35 * hot, 0.08 + 0.25 * hot], axis=1)
        limb = np.clip(1.0 - np.abs(nc[:, 2]), 0, 1) ** 3
        col[t_ids] = (base * sh[:, None] * 1.05 + limb[:, None] * np.array([1.0, 0.45, 0.1]) * 0.7) * sim.tint[t_ids][:, None]
    if len(m_ids) and sim.moon_c is not None:
        pos[m_ids] = sim.moon_c + (pos[m_ids] - sim.moon_c) * 1.55
        rc_m = (pos[m_ids] - sim.cE - center) @ R.T
        z[m_ids] = rc_m[:, 2] + dist
        sx[m_ids] = cx + f * rc_m[:, 0] / z[m_ids]
        syy[m_ids] = cy_ - f * rc_m[:, 1] / z[m_ids]
        nl = pos[m_ids] - sim.moon_c
        nl /= np.linalg.norm(nl, axis=1, keepdims=True) + 1e-6
        nc = nl @ R.T
        sh = 0.22 + 0.95 * np.clip(nc @ LIGHT, 0, 1)
        warm = heat[m_ids][:, None]
        col[m_ids] = np.array([0.95, 0.93, 0.90]) * sh[:, None] * 1.15 * (1 - 0.5 * warm) + np.array([1.2, 0.8, 0.4]) * warm * 0.8

    zb = np.full((height, width), 1e9, np.float32)
    ids = np.concatenate([e_ids, t_ids, m_ids])
    ids = ids[np.argsort(z[ids])[::-1]]
    ix = np.round(sx[ids]).astype(np.int32)
    iy = np.round(syy[ids]).astype(np.int32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            xx, yy = ix + dx, iy + dy
            ok = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            img[yy[ok], xx[ok]] = col[ids[ok]]
            zb[yy[ok], xx[ok]] = np.minimum(zb[yy[ok], xx[ok]], z[ids[ok]])

    glow = np.zeros((height, width, 3), np.float32)
    di = np.where(st == 2)[0]
    if len(di):
        jx, jy = sx[di], syy[di]
        ix = np.clip(np.round(jx).astype(np.int32), 0, width - 1)
        iy = np.clip(np.round(jy).astype(np.int32), 0, height - 1)
        vis = (z[di] <= zb[iy, ix] + 0.03) & (jx >= 0) & (jx < width - 1) & (jy >= 0) & (jy < height - 1)
        h = heat[di]
        tt = sim.body[di] == 1
        cc = np.zeros((len(di), 3), np.float32)
        cc[tt] = np.stack([1.15 + 0.3 * h[tt], 0.42 + 0.45 * h[tt], 0.10 + 0.55 * h[tt] ** 2], axis=1)
        cc[~tt] = np.stack([0.55 + 0.6 * h[~tt], 0.62 + 0.25 * h[~tt], 1.0 - 0.3 * h[~tt]], axis=1)
        cc *= (0.18 * np.clip(dist / z[di], 0.6, 1.4) * (1.0 + 0.25 * h))[:, None] * sim.tint[di][:, None]
        splat([glow[:, :, 0], glow[:, :, 1], glow[:, :, 2]], jx[vis], jy[vis], cc[vis, 0], cc[vis, 1], cc[vis, 2])

    b1 = upsample(gaussian_blur(downsample(glow, 2), 4), height, width)
    b2 = upsample(gaussian_blur(downsample(glow, 4), 8), height, width)
    b3 = upsample(gaussian_blur(downsample(glow, 8), 10), height, width)
    img += glow + 0.55 * b1 + 0.30 * b2 + 0.10 * b3
    img += 0.12 * upsample(gaussian_blur(downsample(img, 4), 6), height, width)

    x = np.maximum(0.0, img * 1.12)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    rgb = np.clip(np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.15) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def main():
    parser = argparse.ArgumentParser(description="3D Moon Formation Simulation in Python (giant impact)")
    parser.add_argument("--out", default="moon_formation_3d.png", help="Output PNG path")
    parser.add_argument("--video", default=None, help="Optional output MP4 path (requires ffmpeg)")
    parser.add_argument("--seconds", type=float, default=16.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate")
    parser.add_argument("--particles", type=int, default=200000, help="Number of particles")
    args = parser.parse_args()

    print(f"Spawning {args.particles:,} particles: early Earth + Theia...")
    sim = MoonFormation(particles=args.particles)
    steps_per_second = 100  # simulation steps per simulated second

    if args.video:
        n_frames = int(args.seconds * args.fps)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", "1080x1080", "-r", str(args.fps),
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        sim_t_end = 23.9
        for i in range(n_frames):
            u = i / max(n_frames - 1, 1)
            target = u * sim_t_end
            while sim.t < target:
                sim.step()
            img = render(sim, 1080, 1080, yaw=-0.05 + 0.6 * u, pitch=0.38 + 0.05 * math.sin(u * 6.0))
            proc.stdin.write(img.tobytes())
            if (i + 1) % 30 == 0:
                print(f"  frame {i + 1}/{n_frames}  {sim.counts()}")
        proc.stdin.close()
        proc.wait()
        print(f"Saved {args.video}")
    else:
        # Advance to the moment the debris ring and the newborn Moon are both visible
        while sim.t < 14.0:
            sim.step(steps_per_second // 10)
        img = render(sim, 1080, 1080, yaw=0.1, pitch=0.38)
        img.save(args.out)
        print(f"Saved {args.out}  {sim.counts()}")


if __name__ == "__main__":
    main()
