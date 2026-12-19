#!/usr/bin/env python3
"""
3D Black Hole Accretion Disk Simulation in Python
=================================================
Featured on: Code Crunch (@codecrunch98)
Short Title: I Coded a 3D Black Hole in Python

What it does
------------
Simulates and renders a 3D Interstellar-style Gargantua black hole using
185,000+ glowing particles in pure Python (NumPy + Pillow), complete with:
  - Pitch-black Schwarzschild event horizon shadow & razor-sharp photon ring
  - 3D equatorial accretion disk with Keplerian differential rotation
  - Gravitationally lensed upper and lower arches bending far-side light
  - Relativistic Doppler beaming (approaching side white-gold, receding orange-red)
  - 3-pass float32 HDR additive bloom with ACES filmic tone mapping
  - Smooth 3D perspective camera orbit over a deep-space starfield

Requirements
------------
  pip install numpy pillow
  (Optional, for MP4 video export: ffmpeg installed on your PATH)

How to run
----------
  # Save a high-res PNG render (default: black_hole_3d.png)
  python3 black_hole_3d.py

  # Render a 10-second 30 fps 3D orbiting MP4 animation (requires ffmpeg)
  python3 black_hole_3d.py --video black_hole_3d.mp4 --seconds 10 --fps 30
"""
import argparse
import math
import subprocess
import sys
import numpy as np
from PIL import Image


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
    y0, x0 = np.floor(y).astype(np.int32), np.floor(x).astype(np.int32)
    y1, x1 = np.minimum(y0 + 1, sh - 1), np.minimum(x0 + 1, sw - 1)
    wy, wx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    tmp = arr[y0] * (1.0 - wy) + arr[y1] * wy
    return tmp[:, x0] * (1.0 - wx) + tmp[:, x1] * wx


def init_scene(seed=42):
    """Initialize 185,400 particles across stars, photon ring, disk, arches, and dust."""
    rng = np.random.default_rng(seed)

    # Background 3D starfield (2,400 stars)
    n_stars = 2400
    u = rng.uniform(-1.0, 1.0, n_stars).astype(np.float32)
    phi = rng.uniform(0.0, 2.0 * np.pi, n_stars).astype(np.float32)
    rad = rng.uniform(22.0, 38.0, n_stars).astype(np.float32)
    s_xy = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    stars_pos = np.stack([rad * s_xy * np.cos(phi), rad * u, rad * s_xy * np.sin(phi)], axis=1)
    stars_bright = (rng.power(0.35, n_stars) * 0.9 + 0.15).astype(np.float32)

    # Photon ring (18,000 particles)
    n_ring = 18000
    ring_theta = rng.uniform(0.0, 2.0 * np.pi, n_ring).astype(np.float32)
    ring_r = np.clip(1.012 + rng.exponential(0.022, n_ring), 1.008, 1.14).astype(np.float32)
    ring_speed = (2.9 + rng.uniform(-0.3, 0.3, n_ring)).astype(np.float32)
    ring_w = rng.uniform(0.6, 1.25, n_ring).astype(np.float32)

    # 3D Equatorial Accretion Disk (110,000 particles)
    n_disk = 110000
    disk_r = (1.20 + (rng.uniform(0.0, 1.0, n_disk) ** 1.65) * 4.35).astype(np.float32)
    disk_theta0 = rng.uniform(0.0, 2.0 * np.pi, n_disk).astype(np.float32)
    disk_y = (rng.normal(0.0, 1.0, n_disk) * (0.024 + 0.026 * (disk_r - 1.2))).astype(np.float32)
    disk_omega = (3.5 / (disk_r ** 1.38)).astype(np.float32)
    disk_seed = rng.uniform(0.0, 2.0 * np.pi, n_disk).astype(np.float32)
    disk_w = (rng.uniform(0.55, 1.35, n_disk) * np.exp(-0.40 * (disk_r - 1.20))).astype(np.float32)

    # Gravitationally Lensed Upper & Lower Arches (36,000 + 18,000 particles)
    def make_arch(n, r_min, r_span, exp_p, jitter_sd, decay):
        r = (r_min + (rng.uniform(0.0, 1.0, n) ** exp_p) * r_span).astype(np.float32)
        th = rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32)
        om = (3.2 / (r ** 1.35)).astype(np.float32)
        jit = rng.normal(0.0, jitter_sd, n).astype(np.float32)
        w = (rng.uniform(0.5, 1.2, n) * np.exp(-decay * (r - r_min))).astype(np.float32)
        return r, th, om, jit, w

    up_arch = make_arch(36000, 1.12, 3.15, 1.90, 0.022, 0.58)
    lo_arch = make_arch(18000, 1.10, 2.50, 1.85, 0.018, 0.62)

    return {
        "stars_pos": stars_pos, "stars_bright": stars_bright,
        "ring_theta": ring_theta, "ring_r": ring_r, "ring_speed": ring_speed, "ring_w": ring_w,
        "disk_r": disk_r, "disk_theta0": disk_theta0, "disk_y": disk_y,
        "disk_omega": disk_omega, "disk_seed": disk_seed, "disk_w": disk_w,
        "up_arch": up_arch, "lo_arch": lo_arch,
    }


def doppler_color(temp, doppler):
    """Blackbody plasma color shifted by relativistic Doppler beaming."""
    t_eff = np.clip(temp + 0.34 * doppler, 0.0, 1.35)
    beam = np.power(np.clip(1.0 + 0.52 * doppler, 0.34, 1.80), 1.85)
    r = np.clip(0.62 + 0.72 * t_eff, 0.0, 1.40) * beam
    g = np.clip(0.06 + 0.66 * (t_eff ** 1.62), 0.0, 1.25) * beam
    b = np.clip(0.008 + 0.54 * (np.maximum(0.0, t_eff - 0.32) ** 2.35), 0.0, 1.15) * beam
    return r, g, b


def splat(buf_r, buf_g, buf_b, sx, sy, cr, cg, cb, width, height):
    ix, iy = np.rint(sx).astype(np.int32), np.rint(sy).astype(np.int32)
    valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    if not np.any(valid):
        return
    idx = iy[valid] * width + ix[valid]
    n_pix = width * height
    buf_r += np.bincount(idx, weights=cr[valid], minlength=n_pix)
    buf_g += np.bincount(idx, weights=cg[valid], minlength=n_pix)
    buf_b += np.bincount(idx, weights=cb[valid], minlength=n_pix)


def render_frame(t, scene, width=1080, height=1080):
    """Render one frame of the 3D Black Hole with HDR additive bloom."""
    n_pix = width * height
    buf_r = np.zeros(n_pix, dtype=np.float64)
    buf_g = np.zeros(n_pix, dtype=np.float64)
    buf_b = np.zeros(n_pix, dtype=np.float64)

    cx, cy = width * 0.5, height * 0.5
    focal = float(min(width, height))
    yaw = 0.25 + t * 0.22
    pitch = math.radians(10.0 + 10.0 * math.sin(t * 0.35))
    roll = math.radians(-11.0 + 4.5 * math.sin(t * 0.28))
    cam_dist = 9.8 - 0.7 * math.sin(t * 0.26)

    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    Ry = np.array([[cyaw, 0, syaw], [0, 1, 0], [-syaw, 0, cyaw]], dtype=np.float32)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    Rr = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    R_cam = Rr @ Rp @ Ry
    r_shadow_px = focal / cam_dist

    # 1. Background stars
    sp_cam = scene["stars_pos"] @ R_cam.T
    sz = sp_cam[:, 2] + cam_dist
    m = sz > 1.0
    sx_s = cx + focal * (sp_cam[m, 0] / sz[m])
    sy_s = cy - focal * (sp_cam[m, 1] / sz[m])
    ok = np.hypot(sx_s - cx, sy_s - cy) > r_shadow_px * 1.01
    sb = scene["stars_bright"][m][ok] * 0.75
    splat(buf_r, buf_g, buf_b, sx_s[ok], sy_s[ok], sb * 0.9, sb * 0.92, sb, width, height)

    # 2. Main 3D equatorial accretion disk (split into back and front halves)
    ra = scene["disk_r"]
    th = scene["disk_theta0"] + scene["disk_omega"] * t
    p_world = np.stack([ra * np.cos(th), scene["disk_y"], ra * np.sin(th)], axis=1)
    p_cam = p_world @ R_cam.T
    zc = p_cam[:, 2] + cam_dist
    valid_z = zc > 1.2

    vx, vz = -np.sin(th), np.cos(th)
    v_cam_z = R_cam[2, 0] * vx + R_cam[2, 2] * vz
    doppler = -v_cam_z * np.clip(1.65 / np.sqrt(ra), 0.35, 1.0)
    spiral = 0.55 + 0.45 * np.sin(3.0 * th + 3.4 * np.log(ra) + scene["disk_seed"] * 0.25)
    temp = np.clip(1.16 - 0.25 * (ra - 1.20), 0.04, 1.0) * (0.80 + 0.20 * spiral)
    cr_k, cg_k, cb_k = doppler_color(temp, doppler)
    inten = scene["disk_w"] * spiral * 0.58
    cr_k, cg_k, cb_k = cr_k * inten, cg_k * inten, cb_k * inten

    sx_d = cx + focal * (p_cam[:, 0] / zc)
    sy_d = cy - focal * (p_cam[:, 1] / zc)
    back_m = valid_z & (p_cam[:, 2] >= 0.0) & (np.hypot(sx_d - cx, sy_d - cy) > r_shadow_px * 0.99)
    splat(buf_r, buf_g, buf_b, sx_d[back_m], sy_d[back_m], cr_k[back_m], cg_k[back_m], cb_k[back_m], width, height)

    # 3. Gravitationally lensed upper & lower arches
    pitch_factor = 1.0 + 0.20 * math.sin(pitch)
    for sign, arch, bend, amp in [
        (1.0, scene["up_arch"], 0.28 * pitch_factor, 0.62),
        (-1.0, scene["lo_arch"], 0.19 / pitch_factor, 0.45),
    ]:
        ar, ath0, aom, ajit, aw = arch
        phi_a = ((ath0 + aom * t) % (2.0 * np.pi)) * 0.5
        u_c = -ar * np.cos(phi_a)
        r_a = 1.028 + (ar - 1.10) * bend + ajit
        u_cl = np.clip(u_c / (r_a * 1.14 + 1e-6), -1.0, 1.0)
        v_a = sign * r_a * np.sqrt(np.maximum(0.0, 1.0 - u_cl * u_cl)) * (0.28 + 0.72 * np.sin(phi_a))
        ux, vy = u_c * cr - v_a * sr, u_c * sr + v_a * cr
        proj = focal / (cam_dist + 0.35)
        sx_a, sy_a = cx + ux * proj, cy - vy * proj
        vis = np.hypot(sx_a - cx, sy_a - cy) > r_shadow_px * 0.995
        dop_a = np.clip(-u_c / (ar + 0.2), -1.0, 1.0) * 0.88
        sp_a = 0.58 + 0.42 * np.sin(5.0 * phi_a + 3.4 * np.log(ar) - t * 2.0)
        t_a = np.clip(1.10 - 0.28 * (ar - 1.10), 0.06, 1.0) * (0.82 + 0.18 * sp_a)
        cra, cga, cba = doppler_color(t_a, dop_a)
        ia = aw * sp_a * amp
        splat(buf_r, buf_g, buf_b, sx_a[vis], sy_a[vis], (cra * ia)[vis], (cga * ia)[vis], (cba * ia)[vis], width, height)

    # 4. Event horizon abyssal mask
    yy, xx = np.ogrid[:height, :width]
    r_px = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    inner = (r_px < r_shadow_px * 0.985).ravel()
    buf_r[inner] = 0.0
    buf_g[inner] = 0.0
    buf_b[inner] = 0.0

    # 5. Photon ring + front half of accretion disk
    rth = scene["ring_theta"] + scene["ring_speed"] * t
    rr = scene["ring_r"] * r_shadow_px
    crr, cgr, cbr = doppler_color(np.full_like(rr, 1.15), -np.cos(rth - roll) * 0.55)
    ra_amp = scene["ring_w"] * 0.72
    splat(buf_r, buf_g, buf_b, cx + rr * np.cos(rth), cy - rr * np.sin(rth), crr * ra_amp, cgr * ra_amp, cbr * ra_amp, width, height)

    front_m = valid_z & (p_cam[:, 2] < 0.0)
    splat(buf_r, buf_g, buf_b, sx_d[front_m], sy_d[front_m], cr_k[front_m], cg_k[front_m], cb_k[front_m], width, height)

    # 6. 3-pass float32 HDR additive bloom + ACES filmic tone mapping
    hdr = np.stack([buf_r.reshape(height, width), buf_g.reshape(height, width), buf_b.reshape(height, width)], axis=2).astype(np.float32)
    shadow_att = np.clip((r_px - r_shadow_px * 0.78) / (r_shadow_px * 0.26 + 1e-6), 0.0, 1.0)
    shadow_att = (1.0 - 0.82 * (1.0 - shadow_att))[:, :, None].astype(np.float32)

    d2 = downsample(hdr, 2)
    g1 = upsample(gaussian_blur(d2, 3, 3), height, width)
    d4 = downsample(d2, 2)
    g2 = upsample(gaussian_blur(d4, 6, 3), height, width)
    d8 = downsample(d4, 2)
    g3 = upsample(gaussian_blur(d8, 9, 3), height, width)

    comb = hdr * 1.08 + g1 * 1.10 + (g2 * 0.85 + g3 * 0.48) * shadow_att
    comb[:, :, 0] += 0.003
    comb[:, :, 1] += 0.003
    comb[:, :, 2] += 0.009

    mapped = np.clip((comb * (2.51 * comb + 0.03)) / (comb * (2.43 * comb + 0.59) + 0.14), 0.0, 1.0)
    return Image.fromarray((np.power(mapped, 1.0 / 2.15) * 255.0).astype(np.uint8), mode="RGB")


def main():
    parser = argparse.ArgumentParser(description="3D Black Hole Accretion Disk in Python")
    parser.add_argument("--output", default="black_hole_3d.png", help="Output PNG path")
    parser.add_argument("--video", default=None, help="Optional MP4 output path (requires ffmpeg)")
    parser.add_argument("--seconds", type=float, default=8.0, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Video FPS")
    parser.add_argument("--size", type=int, default=1080, help="Render width/height in pixels")
    args = parser.parse_args()

    scene = init_scene(seed=42)
    if args.video:
        n_frames = int(args.seconds * args.fps)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{args.size}x{args.size}", "-r", str(args.fps),
            "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", args.video,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n_frames):
            img = render_frame(i / args.fps, scene, args.size, args.size)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        sys.exit(proc.wait())
    else:
        img = render_frame(4.5, scene, args.size, args.size)
        img.save(args.output)
        print(f"Saved {args.output} ({args.size}x{args.size})")


if __name__ == "__main__":
    main()
