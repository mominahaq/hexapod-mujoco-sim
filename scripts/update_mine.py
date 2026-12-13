from pathlib import Path
import re

p = Path("hexapod_mesh_sim.py")
src = p.read_text(encoding="utf-8")

new_terrain_block = '''HF_HX, HF_HY = 8.0, 8.0
HF_ELEV_MAX = 0.14
HF_BASE = 0.015
_MINE_H_CACHE = None


def make_mine_heights(nrow=280, ncol=280, hx=HF_HX, hy=HF_HY, seed=23):
    """16 m x 16 m rugged terrain with slopes, ledges/undulations, and a tiny start pad."""
    global _MINE_H_CACHE
    if _MINE_H_CACHE is not None and _MINE_H_CACHE.shape == (nrow, ncol):
        return _MINE_H_CACHE
    import numpy as np
    rng = np.random.default_rng(seed)
    h = np.zeros((nrow, ncol), dtype=np.float64)
    for scale, weight in ((4, 0.30), (9, 0.28), (20, 0.22), (45, 0.20)):
        grid = rng.random((max(4, nrow // scale), max(4, ncol // scale)))
        k = np.ones(4) / 4
        grid = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, grid)
        grid = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, grid)
        ys = np.clip(np.linspace(0, grid.shape[0] - 1, nrow), 0, grid.shape[0] - 1)
        xs = np.clip(np.linspace(0, grid.shape[1] - 1, ncol), 0, grid.shape[1] - 1)
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        y1, x1 = np.minimum(y0 + 1, grid.shape[0] - 1), np.minimum(x0 + 1, grid.shape[1] - 1)
        wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
        up = ((1 - wy) * (1 - wx) * grid[y0[:, None], x0[None, :]] +
              (1 - wy) * wx * grid[y0[:, None], x1[None, :]] +
              wy * (1 - wx) * grid[y1[:, None], x0[None, :]] +
              wy * wx * grid[y1[:, None], x1[None, :]])
        h += weight * np.power(np.clip(up, 0.0, 1.0), 1.10)

    h = (h - h.min()) / max(1e-9, h.max() - h.min())
    x_m = np.linspace(-hx, hx, ncol)[None, :]
    y_m = np.linspace(-hy, hy, nrow)[:, None]

    # Gentle inclined slopes and cross-slope along the robot path
    slope_ramp = np.clip((x_m - 0.65) / 1.15, 0.0, 1.0)
    slope_ramp = slope_ramp * slope_ramp * (3 - 2 * slope_ramp)
    side_grade = 0.16 * np.sin(0.85 * y_m) * np.clip((x_m - 0.4) / 1.0, 0.0, 1.0)
    h = np.clip(0.82 * h + 0.34 * slope_ramp + side_grade, 0.0, 1.0)

    dist_origin = np.hypot(x_m, y_m)
    start_blend = np.clip((dist_origin - 0.25) / 0.25, 0.0, 1.0)
    start_blend = start_blend * start_blend * (3 - 2 * start_blend)

    edge_x = np.clip(np.minimum(x_m + hx, hx - x_m) / 0.6, 0.0, 1.0)
    edge_y = np.clip(np.minimum(y_m + hy, hy - y_m) / 0.6, 0.0, 1.0)
    _MINE_H_CACHE = h * start_blend * np.minimum(edge_x, edge_y)
    return _MINE_H_CACHE


def terrain_z_at(x, y, h_grid):
    import numpy as np
    nrow, ncol = h_grid.shape
    u = np.clip((x + HF_HX) / (2.0 * HF_HX), 0.0, 1.0) * (ncol - 1)
    v = np.clip((y + HF_HY) / (2.0 * HF_HY), 0.0, 1.0) * (nrow - 1)
    ix, iy = int(round(u)), int(round(v))
    return HF_BASE + HF_ELEV_MAX * float(h_grid[iy, ix])


def build_mine_extras_xml(seed=23):
    """Small step, raised ledge, slightly larger rocks, small rocks, and gravel on surface."""
    import math, numpy as np
    h_grid = make_mine_heights()
    rng = np.random.default_rng(seed + 400)
    parts = []

    # Small step (~6.4 cm high) ahead at x = 1.05 m
    step_x, step_y = 1.05, 0.0
    step_hz = 0.032
    step_z0 = terrain_z_at(step_x, step_y, h_grid)
    parts.append(
        f'<geom name="small_step" contype="1" conaffinity="1" type="box" '
        f'pos="{step_x:.3f} {step_y:.3f} {step_z0 + step_hz:.3f}" size="0.18 0.70 {step_hz:.3f}" '
        f'rgba="0.54 0.43 0.30 1" friction="0.95 0.02 0.005"/>'
    )

    # Raised ledge (~8.4 cm high) further ahead at x = 2.05 m
    ledge_x, ledge_y = 2.05, 0.0
    ledge_hz = 0.042
    ledge_z0 = terrain_z_at(ledge_x, ledge_y, h_grid)
    parts.append(
        f'<geom name="raised_ledge" contype="1" conaffinity="1" type="box" '
        f'pos="{ledge_x:.3f} {ledge_y:.3f} {ledge_z0 + ledge_hz:.3f}" size="0.34 0.85 {ledge_hz:.3f}" '
        f'rgba="0.46 0.39 0.31 1" friction="0.95 0.02 0.005"/>'
    )

    # Slightly larger rocks (8 to 15 cm across)
    for k in range(38):
        if k < 14:
            lx = float(rng.uniform(0.65, 3.3))
            ly = float(rng.uniform(-0.95, 0.95))
        else:
            ang = float(rng.uniform(-math.pi, math.pi))
            rad = float(rng.uniform(0.75, 6.2))
            lx = rad * math.cos(ang)
            ly = rad * math.sin(ang)
        if math.hypot(lx, ly) < 0.45:
            continue
        lsx = float(rng.uniform(0.080, 0.150))
        lsy = float(rng.uniform(0.080, 0.150))
        lsz = float(rng.uniform(0.045, 0.085))
        lz = terrain_z_at(lx, ly, h_grid) + lsz * 0.45
        lrx = float(rng.uniform(-0.22, 0.22))
        lry = float(rng.uniform(-0.22, 0.22))
        lrz = float(rng.uniform(0, 2 * math.pi))
        lshade = float(rng.uniform(0.22, 0.34))
        parts.append(
            f'<geom name="large_rock_{k}" contype="1" conaffinity="1" type="ellipsoid" '
            f'pos="{lx:.3f} {ly:.3f} {lz:.3f}" size="{lsx:.3f} {lsy:.3f} {lsz:.3f}" '
            f'euler="{lrx:.3f} {lry:.3f} {lrz:.3f}" '
            f'rgba="{lshade:.2f} {lshade*0.90:.2f} {lshade*0.80:.2f} 1" friction="0.92 0.02 0.005"/>'
        )

    # Small rocks (3.5 to 8.5 cm)
    for i in range(150):
        if i < 40:
            bx = float(rng.uniform(0.45, 3.4))
            by = float(rng.uniform(-0.90, 0.90))
        else:
            angle = float(rng.uniform(-math.pi, math.pi))
            radius = float(rng.uniform(0.55, 6.5))
            bx = radius * math.cos(angle)
            by = radius * math.sin(angle)
        if math.hypot(bx, by) < 0.38:
            continue
        sx = float(rng.uniform(0.035, 0.085))
        sy = float(rng.uniform(0.035, 0.085))
        sz = float(rng.uniform(0.022, 0.050))
        bz = terrain_z_at(bx, by, h_grid) + sz * 0.45
        rx = float(rng.uniform(-0.25, 0.25))
        ry = float(rng.uniform(-0.25, 0.25))
        rz = float(rng.uniform(0, 2 * math.pi))
        shade = float(rng.uniform(0.26, 0.39))
        parts.append(
            f'<geom name="rock_{i}" contype="1" conaffinity="1" type="ellipsoid" '
            f'pos="{bx:.3f} {by:.3f} {bz:.3f}" size="{sx:.3f} {sy:.3f} {sz:.3f}" '
            f'euler="{rx:.3f} {ry:.3f} {rz:.3f}" '
            f'rgba="{shade:.2f} {shade*0.92:.2f} {shade*0.82:.2f} 1" friction="0.9 0.02 0.005"/>'
        )

    # Gravel pebbles (1.2 to 3.2 cm)
    for j in range(300):
        gx = float(rng.uniform(0.35, 3.4))
        gy = float(rng.uniform(-0.95, 0.95))
        if math.hypot(gx, gy) < 0.35:
            continue
        gsx = float(rng.uniform(0.012, 0.032))
        gsy = float(rng.uniform(0.012, 0.032))
        gsz = float(rng.uniform(0.008, 0.018))
        gz = terrain_z_at(gx, gy, h_grid) + gsz * 0.45
        grz = float(rng.uniform(0, 2 * math.pi))
        gshade = float(rng.uniform(0.42, 0.56))
        parts.append(
            f'<geom name="gravel_{j}" contype="1" conaffinity="1" type="ellipsoid" '
            f'pos="{gx:.3f} {gy:.3f} {gz:.3f}" size="{gsx:.3f} {gsy:.3f} {gsz:.3f}" '
            f'euler="0 0 {grz:.3f}" '
            f'rgba="{gshade:.2f} {gshade*0.94:.2f} {gshade*0.86:.2f} 1" friction="0.85 0.02 0.005"/>'
        )
    return "\\n    ".join(parts)
'''

pattern = re.compile(
    r"def make_mine_heights\(.*?\n(?=# ============================ MODEL)",
    re.DOTALL,
)
assert pattern.search(src), "Could not locate make_mine_heights in hexapod_mesh_sim.py"
src = pattern.sub(new_terrain_block + "\n\n", src, count=1)

# Tone down lighting slightly for a darker, glare-free arena
src = re.sub(
    r'<headlight ambient="[^"]*" diffuse="[^"]*" specular="[^"]*"/>',
    '<headlight ambient="0.26 0.26 0.28" diffuse="0.50 0.50 0.52" specular="0.10 0.10 0.10"/>',
    src,
)
src = re.sub(
    r'<rgba haze="[^"]*"/>',
    '<rgba haze="0.42 0.45 0.49 1"/>',
    src,
)
src = re.sub(
    r'rgba="0\.62 0\.59 0\.54 1"',
    'rgba="0.33 0.30 0.26 1"',
    src,
)

p.write_text(src, encoding="utf-8")
print("Updated hexapod_mesh_sim.py successfully.")