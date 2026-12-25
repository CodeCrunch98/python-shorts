#!/usr/bin/env python3
"""
3D Fluid Simulation in Python
=============================
Featured on: Code Crunch (@codecrunch98)
Short Title: 3D Fluid Simulation in Python (100,000 Particles) #python

What it does
------------
Simulates a glowing cube of fluid dropping into a 3D glass tank, splashing
against the walls, and settling into waves, rendered in pure Python
(NumPy + Pillow). A second mode compares 0% viscosity (watery splash) with
100% viscosity (thick honey-like flow) side by side.

The solver is a FLIP (Fluid-Implicit-Particle) simulation:
  - Particles carry the fluid velocity and position
  - Particle velocities are transferred to a staggered MAC grid (P2G)
  - Gravity is applied on the grid, then a pressure projection makes the
    velocity field divergence-free (incompressible), with solid tank walls
  - Grid velocities are transferred back to particles (G2P), blending
    FLIP (lively splashes) and PIC (smooth, damped flow)
  - Particles are advected through the grid velocity and collide with the
    glass walls and floor
  - Viscosity is modelled by diffusing the grid velocity and lowering the
    FLIP/PIC ratio, so 100% viscosity flows like thick honey
  - A light particle separation pass keeps the fluid from clumping

Rendering:
  - 3D perspective camera that slowly orbits the tank
  - Particles are colour-mapped by speed: deep blue (slow) to cyan/teal to
    white foam (fast); the viscous fluid glows amber and gold
  - Additive splatting with float32 HDR bloom and filmic tone mapping
  - Wireframe glass tank on a pitch-black background

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a PNG of the splash (default: fluid_3d.png)
  python3 fluid_3d.py

  # Side-by-side 0% vs 100% viscosity comparison PNG
  python3 fluid_3d.py --compare --out fluid_compare.png

  # Render a 10-second 30 fps MP4 (requires ffmpeg)
  python3 fluid_3d.py --video fluid_3d.mp4 --seconds 10 --fps 30
  python3 fluid_3d.py --compare --video fluid_compare.mp4 --seconds 10

  # Change the particle count (the Short uses 100,000)
  python3 fluid_3d.py --particles 100000
"""
import argparse
import math
import subprocess
import numpy as np
from PIL import Image


# ----------------------------------------------------------------------------
# FLIP solver
# ----------------------------------------------------------------------------
class FlipFluid:
    """Minimal 3D FLIP fluid in a box tank: x,z in [-1, 1], y in [0, height]."""

    def __init__(self, n=20000, dx=0.05, viscosity=0.0, seed=7, tank_height=2.0):
        self.n = n
        self.dx = dx
        self.bx = self.bz = 1.0
        self.by = tank_height
        self.g = 9.8
        self.viscosity = float(np.clip(viscosity, 0.0, 1.0))
        # 0% viscosity: mostly FLIP (splashy). 100%: mostly PIC (thick, damped).
        self.flip_ratio = 0.95 - 0.45 * self.viscosity
        self.visc_iters = int(round(12 * self.viscosity))
        self.visc_alpha = 0.6

        self.nx = int(math.ceil(2 * self.bx / dx)) + 2
        self.ny = int(math.ceil(self.by / dx)) + 3
        self.nz = int(math.ceil(2 * self.bz / dx)) + 2
        self.ox, self.oy, self.oz = -self.bx - dx, -dx, -self.bz - dx
        shape = (self.nx + 1, self.ny + 1, self.nz + 1)
        self.u = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.w = np.zeros(shape, np.float32)
        self.rng = np.random.default_rng(seed)
        self._spawn_cube()

    def _spawn_cube(self):
        side = 0.95
        spacing = (side ** 3 / self.n) ** (1 / 3)
        k = max(1, int(round(side / spacing)))
        g = (np.arange(k) + 0.5) / k * side - side / 2
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        if len(pts) < self.n:
            extra = self.rng.uniform(-side / 2, side / 2, (self.n - len(pts), 3))
            pts = np.concatenate([pts, extra])
        pts = pts[: self.n] + self.rng.uniform(-0.25, 0.25, (self.n, 3)) * (side / k)
        pts[:, 1] += 1.5
        self.pos = pts.astype(np.float32)
        self.vel = np.zeros_like(self.pos)

    # grid helpers -----------------------------------------------------------
    def _cell_index(self, p):
        i = np.floor((p[:, 0] - self.ox) / self.dx).astype(np.int32)
        j = np.floor((p[:, 1] - self.oy) / self.dx).astype(np.int32)
        k = np.floor((p[:, 2] - self.oz) / self.dx).astype(np.int32)
        return (np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1), np.clip(k, 0, self.nz - 1))

    def _splat(self, field, weight, offset, values):
        """Trilinear scatter of particle values onto a staggered grid component."""
        g = (self.pos - np.array([self.ox, self.oy, self.oz], np.float32)) / self.dx - np.array(offset, np.float32)
        base = np.floor(g).astype(np.int32)
        fr = g - base
        shape = field.shape
        for dk in (0, 1):
            for dj in (0, 1):
                for di in (0, 1):
                    ii = base[:, 0] + di
                    jj = base[:, 1] + dj
                    kk = base[:, 2] + dk
                    wgt = ((fr[:, 0] if di else 1 - fr[:, 0]) *
                           (fr[:, 1] if dj else 1 - fr[:, 1]) *
                           (fr[:, 2] if dk else 1 - fr[:, 2]))
                    ok = ((ii >= 0) & (ii < shape[0]) & (jj >= 0) & (jj < shape[1]) &
                          (kk >= 0) & (kk < shape[2]))
                    idx = (ii[ok], jj[ok], kk[ok])
                    np.add.at(field, idx, values[ok] * wgt[ok])
                    np.add.at(weight, idx, wgt[ok])

    def _sample(self, field, offset, pos=None):
        """Trilinear gather from a staggered grid component."""
        p = self.pos if pos is None else pos
        g = (p - np.array([self.ox, self.oy, self.oz], np.float32)) / self.dx - np.array(offset, np.float32)
        base = np.floor(g).astype(np.int32)
        fr = (g - base).astype(np.float32)
        shape = field.shape
        out = np.zeros(len(p), np.float32)
        for dk in (0, 1):
            for dj in (0, 1):
                for di in (0, 1):
                    ii = np.clip(base[:, 0] + di, 0, shape[0] - 1)
                    jj = np.clip(base[:, 1] + dj, 0, shape[1] - 1)
                    kk = np.clip(base[:, 2] + dk, 0, shape[2] - 1)
                    wgt = ((fr[:, 0] if di else 1 - fr[:, 0]) *
                           (fr[:, 1] if dj else 1 - fr[:, 1]) *
                           (fr[:, 2] if dk else 1 - fr[:, 2]))
                    out += field[ii, jj, kk] * wgt
        return out

    U_OFF = (0.0, 0.5, 0.5)
    V_OFF = (0.5, 0.0, 0.5)
    W_OFF = (0.5, 0.5, 0.0)

    def _p2g(self):
        for comp, off, field in ((0, self.U_OFF, self.u), (1, self.V_OFF, self.v), (2, self.W_OFF, self.w)):
            field[...] = 0
            wgt = np.zeros_like(field)
            self._splat(field, wgt, off, self.vel[:, comp])
            np.divide(field, wgt, out=field, where=wgt > 1e-8)

    def _classify(self):
        """0 = air, 1 = fluid, 2 = solid (tank walls and floor; the top is open)."""
        counts = np.zeros((self.nx, self.ny, self.nz), np.int32)
        i, j, k = self._cell_index(self.pos)
        np.add.at(counts, (i, j, k), 1)
        t = np.zeros((self.nx + 1, self.ny + 1, self.nz + 1), np.uint8)
        t[: self.nx, : self.ny, : self.nz] = np.where(counts > 0, 1, 0)
        cx = self.ox + (np.arange(self.nx) + 0.5) * self.dx
        cy = self.oy + (np.arange(self.ny) + 0.5) * self.dx
        cz = self.oz + (np.arange(self.nz) + 0.5) * self.dx
        solid_x = (cx < -self.bx) | (cx > self.bx)
        solid_z = (cz < -self.bz) | (cz > self.bz)
        solid_y = cy < 0
        solid = solid_x[:, None, None] | solid_z[None, None, :] | solid_y[None, :, None]
        cells = t[: self.nx, : self.ny, : self.nz]
        cells[solid] = 2
        t[self.nx, :, :] = 2
        t[:, self.ny, :] = 2
        t[:, :, self.nz] = 2
        self.type = t

    def _diffuse(self, f):
        a = self.visc_alpha
        for _ in range(self.visc_iters):
            avg = (np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) +
                   np.roll(f, -1, 1) + np.roll(f, 1, 2) + np.roll(f, -1, 2)) / 6.0
            f[1:-1, 1:-1, 1:-1] += a * (avg[1:-1, 1:-1, 1:-1] - f[1:-1, 1:-1, 1:-1])

    def _enforce_boundary(self):
        t = self.type
        # u face (i,j,k) lies between cells (i-1) and (i)
        solid_u = np.zeros_like(self.u, bool)
        solid_u[1:] |= t[:-1] == 2
        solid_u |= t == 2
        self.u[solid_u] = 0
        solid_v = np.zeros_like(self.v, bool)
        solid_v[:, 1:] |= t[:, :-1] == 2
        solid_v |= t == 2
        self.v[solid_v] = 0
        solid_w = np.zeros_like(self.w, bool)
        solid_w[:, :, 1:] |= t[:, :, :-1] == 2
        solid_w |= t == 2
        self.w[solid_w] = 0

    def _project(self, dt, iters):
        t = self.type
        nx, ny, nz = self.nx, self.ny, self.nz
        tc = t[:nx, :ny, :nz]
        fluid = tc == 1
        dx = self.dx
        div = ((self.u[1:nx + 1, :ny, :nz] - self.u[:nx, :ny, :nz]) +
               (self.v[:nx, 1:ny + 1, :nz] - self.v[:nx, :ny, :nz]) +
               (self.w[:nx, :ny, 1:nz + 1] - self.w[:nx, :ny, :nz])) / dx
        div = np.where(fluid, div, 0).astype(np.float32)

        tp = np.full((nx + 2, ny + 2, nz + 2), 2, np.uint8)
        tp[1:-1, 1:-1, 1:-1] = t[:nx, :ny, :nz]
        # padded type for neighbour lookups; outside is solid
        neigh = [tp[:-2, 1:-1, 1:-1], tp[2:, 1:-1, 1:-1],
                 tp[1:-1, :-2, 1:-1], tp[1:-1, 2:, 1:-1],
                 tp[1:-1, 1:-1, :-2], tp[1:-1, 1:-1, 2:]]
        diag = sum((nb != 2).astype(np.float32) for nb in neigh)
        diag = np.maximum(diag, 1)

        p = np.zeros((nx + 2, ny + 2, nz + 2), np.float32)
        ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        red = ((ii + jj + kk) % 2 == 0) & fluid
        black = ((ii + jj + kk) % 2 == 1) & fluid
        rhs = div * dx * dx / dt
        for _ in range(iters):
            for mask in (red, black):
                c = p[1:-1, 1:-1, 1:-1]
                s = np.zeros_like(c)
                for nb, sl in zip(neigh, [p[:-2, 1:-1, 1:-1], p[2:, 1:-1, 1:-1],
                                          p[1:-1, :-2, 1:-1], p[1:-1, 2:, 1:-1],
                                          p[1:-1, 1:-1, :-2], p[1:-1, 1:-1, 2:]]):
                    s += np.where(nb == 1, sl, 0)
                newp = (s - rhs) / diag
                c[mask] = newp[mask]
        pc = p[1:-1, 1:-1, 1:-1]

        # subtract pressure gradient on interior faces touching fluid
        def grad_update(field, axis, p_left_slice, p_right_slice, t_left, t_right):
            pass

        # u faces i=1..nx-1 between cell i-1 and cell i
        tl = tc[:-1, :, :]
        tr = tc[1:, :, :]
        pl = pc[:-1, :, :]
        pr = pc[1:, :, :]
        ok = (tl != 2) & (tr != 2) & ((tl == 1) | (tr == 1))
        du = dt * (np.where(tr == 1, pr, 0) - np.where(tl == 1, pl, 0)) / dx
        self.u[1:nx, :ny, :nz] -= np.where(ok, du, 0)

        tb = tc[:, :-1, :]
        tt = tc[:, 1:, :]
        pb = pc[:, :-1, :]
        pt = pc[:, 1:, :]
        ok = (tb != 2) & (tt != 2) & ((tb == 1) | (tt == 1))
        dv = dt * (np.where(tt == 1, pt, 0) - np.where(tb == 1, pb, 0)) / dx
        self.v[:nx, 1:ny, :nz] -= np.where(ok, dv, 0)

        tb = tc[:, :, :-1]
        tf = tc[:, :, 1:]
        pb = pc[:, :, :-1]
        pf = pc[:, :, 1:]
        ok = (tb != 2) & (tf != 2) & ((tb == 1) | (tf == 1))
        dw = dt * (np.where(tf == 1, pf, 0) - np.where(tb == 1, pb, 0)) / dx
        self.w[:nx, :ny, 1:nz] -= np.where(ok, dw, 0)
        self._enforce_boundary()

    def _separate(self, radius, strength=0.3):
        """Push apart particles that are closer than radius (keeps volume)."""
        p = self.pos
        i, j, k = self._cell_index(p)
        key = (i.astype(np.int64) * self.ny + j) * self.nz + k
        order = np.argsort(key, kind="stable")
        keys_sorted = key[order]
        disp = np.zeros_like(p)
        cell_lin = np.arange(self.nx * self.ny * self.nz)
        # neighbour cell offsets in linear key space
        for oi in (-1, 0, 1):
            for oj in (-1, 0, 1):
                for ok_ in (-1, 0, 1):
                    shift = (oi * self.ny + oj) * self.nz + ok_
                    nb_key = key + shift
                    lo = np.searchsorted(keys_sorted, nb_key, "left")
                    hi = np.searchsorted(keys_sorted, nb_key, "right")
                    # compare against up to a few particles per neighbour cell
                    for m in range(6):
                        idx = lo + m
                        valid = idx < hi
                        if not valid.any():
                            break
                        other = order[np.minimum(idx, len(order) - 1)]
                        d = p - p[other]
                        dist = np.sqrt((d * d).sum(1))
                        push = valid & (other != np.arange(self.n)) & (dist < radius) & (dist > 1e-6)
                        if push.any():
                            f = np.where(push, (radius - dist) * 0.5 / np.maximum(dist, 1e-6), 0)
                            disp += d * f[:, None]
        self.pos = p + disp * strength

    def step(self, dt, pressure_iters=40):
        self._p2g()
        if self.visc_iters:
            for f in (self.u, self.v, self.w):
                self._diffuse(f)
        u0, v0, w0 = self.u.copy(), self.v.copy(), self.w.copy()
        self.v -= self.g * dt
        self._classify()
        self._enforce_boundary()
        self._project(dt, pressure_iters)
        fl = self.flip_ratio
        new = []
        for comp, off, f, f0 in ((0, self.U_OFF, self.u, u0), (1, self.V_OFF, self.v, v0), (2, self.W_OFF, self.w, w0)):
            pic = self._sample(f, off)
            flip = self.vel[:, comp] + pic - self._sample(f0, off)
            new.append(pic * (1 - fl) + flip * fl)
        self.vel = np.stack(new, 1).astype(np.float32)
        # RK2 advection through the grid
        mid = self.pos + 0.5 * dt * np.stack([self._sample(self.u, self.U_OFF),
                                             self._sample(self.v, self.V_OFF),
                                             self._sample(self.w, self.W_OFF)], 1)
        gv = np.stack([self._sample(self.u, self.U_OFF, mid),
                       self._sample(self.v, self.V_OFF, mid),
                       self._sample(self.w, self.W_OFF, mid)], 1)
        self.pos = (self.pos + dt * gv).astype(np.float32)
        spacing = (0.95 ** 3 / self.n) ** (1 / 3)
        self._separate(radius=spacing * 1.05)
        self._collide()

    def _collide(self):
        eps = 1e-3
        p, v = self.pos, self.vel
        for ax, lo, hi in ((0, -self.bx + eps, self.bx - eps), (2, -self.bz + eps, self.bz - eps),
                           (1, eps, self.by)):
            low = p[:, ax] < lo
            high = p[:, ax] > hi
            p[low, ax] = lo
            p[high, ax] = hi
            v[low, ax] = np.abs(v[low, ax]) * 0.1
            v[high, ax] = -np.abs(v[high, ax]) * 0.1

    def speed(self):
        return np.sqrt((self.vel ** 2).sum(1))


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def _blur1d(arr, radius, axis):
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pad = [(0, 0)] * 3
    pad[axis] = (radius, radius)
    p = np.pad(arr, pad, mode="edge")
    cs = np.cumsum(p, axis=axis, dtype=np.float32)
    zero = np.zeros_like(np.take(cs, [0], axis=axis))
    cs = np.concatenate([zero, cs], axis=axis)
    hi = [slice(None)] * 3
    lo = [slice(None)] * 3
    hi[axis] = slice(k, None)
    lo[axis] = slice(None, -k)
    return (cs[tuple(hi)] - cs[tuple(lo)]) / float(k)


def blur(arr, radius, passes=3):
    for _ in range(passes):
        arr = _blur1d(_blur1d(arr, radius, 0), radius, 1)
    return arr


def resize_bilinear(arr, h, w):
    sh, sw, _ = arr.shape
    y = np.linspace(0, sh - 1, h, dtype=np.float32)
    x = np.linspace(0, sw - 1, w, dtype=np.float32)
    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    tmp = arr[y0] * (1 - wy) + arr[y1] * wy
    return tmp[:, x0] * (1 - wx) + tmp[:, x1] * wx


def splat(buf, sx, sy, col):
    h, w, _ = buf.shape
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    fx = sx - ix
    fy = sy - iy
    ok = (ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)
    ix, iy, fx, fy, col = ix[ok], iy[ok], fx[ok], fy[ok], col[ok]
    for dx_, dy_, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                         (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        for c in range(3):
            np.add.at(buf[..., c], (iy + dy_, ix + dx_), col[:, c] * ww)


def tank_points(height=2.0):
    b = 1.0
    edges = []
    for sz in (-1, 1):
        for yy in (0, height):
            edges.append(((-b, yy, sz * b), (b, yy, sz * b)))
    for sx in (-1, 1):
        for yy in (0, height):
            edges.append(((sx * b, yy, -b), (sx * b, yy, b)))
    for sx in (-1, 1):
        for sz in (-1, 1):
            edges.append(((sx * b, 0, sz * b), (sx * b, height, sz * b)))
    pts = []
    for a, e in edges:
        for t in np.linspace(0, 1, 240):
            pts.append([a[i] + (e[i] - a[i]) * t for i in range(3)])
    return np.array(pts, np.float32)


def project(P, yaw, pitch, W, H, scale, cx=0.5, y_center=0.85):
    cy, sy = math.cos(yaw), math.sin(yaw)
    X = P[:, 0] * cy + P[:, 2] * sy
    Z = -P[:, 0] * sy + P[:, 2] * cy
    cp, sp = math.cos(pitch), math.sin(pitch)
    Y = P[:, 1] * cp - Z * sp
    Z2 = P[:, 1] * sp + Z * cp
    dist = 7.0
    zz = dist - Z2
    f = scale * dist
    return W * cx + f * X / zz, H * 0.60 - f * (Y - y_center) / zz, zz


def palette(speed, viscous):
    if not viscous:
        t = np.clip(speed / 4.5, 0, 1)[:, None]
        c0, c1, c2 = (0.03, 0.30, 0.85), (0.05, 0.85, 0.95), (0.95, 1.0, 1.0)
        mid = 0.45
    else:
        t = np.clip(speed / 3.0, 0, 1)[:, None]
        c0, c1, c2 = (0.95, 0.32, 0.02), (1.0, 0.62, 0.08), (1.0, 0.95, 0.70)
        mid = 0.5
    c0, c1, c2 = (np.array(c, np.float32) for c in (c0, c1, c2))
    return np.where(t < mid, c0 + (c1 - c0) * (t / mid), c1 + (c2 - c1) * ((t - mid) / (1 - mid)))


def render_view(fluids, W, H, yaw, pitch=0.30):
    """fluids: list of (fluid, viscous) drawn side by side."""
    buf = np.zeros((H, W, 3), np.float32)
    n = len(fluids)
    scale = (150.0 if n == 1 else 84.0) * W / (1080 if n == 1 else 1080)
    tank = tank_points()
    for idx, (fl, viscous) in enumerate(fluids):
        cx = 0.5 if n == 1 else (0.25 + 0.5 * idx)
        sx, sy, zz = project(tank, yaw, pitch, W, H, scale, cx)
        splat(buf, sx, sy, np.tile(np.array([0.22, 0.42, 0.55], np.float32), (len(sx), 1)))
        sx, sy, zz = project(fl.pos, yaw, pitch, W, H, scale, cx)
        col = palette(fl.speed(), viscous) * 0.32
        splat(buf, sx, sy, col)
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            splat(buf, sx + ox, sy + oy, col * 0.22)
    small = buf[::2, ::2] if H % 2 == 0 and W % 2 == 0 else buf
    b1 = resize_bilinear(blur(small, 3), H, W)
    b2 = resize_bilinear(blur(buf[::4, ::4], 6), H, W)
    hdr = buf + 0.6 * b1 + 0.4 * b2
    x = np.maximum(hdr * 1.15, 0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    rgb = np.clip(np.power(np.clip(mapped, 0, 1), 1 / 2.15) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def main():
    ap = argparse.ArgumentParser(description="3D fluid simulation in Python (FLIP solver)")
    ap.add_argument("--particles", type=int, default=20000, help="number of fluid particles")
    ap.add_argument("--compare", action="store_true", help="side-by-side 0%% vs 100%% viscosity")
    ap.add_argument("--out", default=None, help="output PNG path")
    ap.add_argument("--video", default=None, help="output MP4 path (requires ffmpeg)")
    ap.add_argument("--seconds", type=float, default=8.0, help="video length in seconds")
    ap.add_argument("--fps", type=int, default=30, help="video frames per second")
    ap.add_argument("--snapshot", type=float, default=0.75, help="simulation time of the PNG snapshot")
    args = ap.parse_args()

    def make_fluids():
        if args.compare:
            n = max(1000, args.particles // 2)
            return [(FlipFluid(n, viscosity=0.0), False), (FlipFluid(n, viscosity=1.0), True)]
        return [(FlipFluid(args.particles, viscosity=0.0), False)]

    W, H = (1280, 720) if args.compare else (1080, 1080)
    substeps = 4
    dt = 1.0 / (args.fps * substeps) if args.video else 1.0 / 120.0

    if args.video:
        fluids = make_fluids()
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "18", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        total = int(args.seconds * args.fps)
        for frame in range(total):
            for _ in range(substeps):
                for fl, _v in fluids:
                    fl.step(dt)
            yaw = 0.62 + 0.08 * frame / args.fps
            proc.stdin.write(render_view(fluids, W, H, yaw).tobytes())
            if frame % args.fps == 0:
                print(f"frame {frame}/{total}", flush=True)
        proc.stdin.close()
        proc.wait()
        print(f"saved {args.video}")
    else:
        fluids = make_fluids()
        steps = int(args.snapshot / dt)
        for s in range(steps):
            for fl, _v in fluids:
                fl.step(dt)
        out = args.out or ("fluid_compare.png" if args.compare else "fluid_3d.png")
        render_view(fluids, W, H, 0.66).save(out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
