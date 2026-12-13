#!/usr/bin/env python3
"""
Hexapod_v2 physics model (MuJoCo) with visual STL meshes + primitive collision shapes.
Scenes: flat | stair | rough | combo | mine
"""
import argparse, math, time
import numpy as np
import mujoco

L1, L2, L3 = 0.05, 0.10, 0.15
BODY_L, BODY_W, BODY_T = 0.25, 0.20, 0.065
BELLY_BELOW_HIP = 0.035
RHO = 1150.0
V_BODY = 568.7
V_COXA, V_FEMUR, V_TIBIA = 111.2, 119.4, 127.4
EXTRA_BODY_KG = 0.6
m_body = V_BODY * 1e-6 * RHO + EXTRA_BODY_KG
m_coxa, m_femur, m_tibia = (v * 1e-6 * RHO for v in (V_COXA, V_FEMUR, V_TIBIA))

TQ_COXA, TQ_FEMUR, TQ_TIBIA = 30 * 0.0981, 40 * 0.0981, 30 * 0.0981
KP, KV = 45.0, 1.2

HIPS = [
    ("L1",  0.1250,  0.0963,   45.0),
    ("L2",  0.0000,  0.1098,   90.0),
    ("L3", -0.1391,  0.1104,  135.0),
    ("R1",  0.1250, -0.0963,  -45.0),
    ("R2",  0.0000, -0.1098,  -90.0),
    ("R3", -0.1391, -0.1104, -135.0),
]
TRIPOD_A = {"L1", "R2", "L3"}

RAY_ANGLES = np.deg2rad(np.arange(25, -61, -5))
RAY_ORIGIN = np.array([BODY_L / 2, 0.0, -0.025])

CFG = dict(
    H_walk=0.15, H_climb=0.185,
    R0=0.20,
    walk_vx=0.12, walk_T=1.2,
    climb_vx=0.06, climb_T=2.4,
    lift_min=0.05, lift_margin=0.05,
    obst_trigger_h=0.07,
    obst_trigger_d=0.35, obst_stop_d=0.14,
    k_level=3.0, k_yaw=1.2,
)

HF_HX, HF_HY = 8.0, 8.0
HF_ELEV_MAX = 0.36
HF_BASE = 0.015
PAD_H = 0.12
_MINE_H_CACHE = None


def make_mine_heights(nrow=280, ncol=280, hx=HF_HX, hy=HF_HY, seed=23):
    """16 m x 16 m rugged terrain with a flat start pad, inclined slopes, and obstacles."""
    global _MINE_H_CACHE
    if _MINE_H_CACHE is not None and _MINE_H_CACHE.shape == (nrow, ncol):
        return _MINE_H_CACHE
    rng = np.random.default_rng(seed)
    h = np.zeros((nrow, ncol), dtype=np.float64)
    for scale, weight in ((4, 0.28), (9, 0.28), (20, 0.22), (45, 0.22)):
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
        h += weight * np.power(np.clip(up, 0.0, 1.0), 1.05)

    h = (h - h.min()) / max(1e-9, h.max() - h.min())
    x_m = np.linspace(-hx, hx, ncol)[None, :]
    y_m = np.linspace(-hy, hy, nrow)[:, None]

    # Blend smoothly to a flat level pad around (0, 0) without creating a ditch
    dist_origin = np.hypot(x_m, y_m)
    pad_w = np.clip((dist_origin - 0.35) / 0.30, 0.0, 1.0)
    pad_w = pad_w * pad_w * (3 - 2 * pad_w)
    h_field = (1.0 - pad_w) * PAD_H + pad_w * (0.20 + 0.55 * h)

    # Clearer forward incline and lateral slope starting past the start pad
    forward_slope = np.clip((x_m - 0.45) / 1.35, 0.0, 1.0)
    forward_slope = forward_slope * forward_slope * (3 - 2 * forward_slope)
    side_slope = 0.28 * np.sin(0.90 * y_m) * np.clip((x_m - 0.40) / 0.90, 0.0, 1.0)
    h_out = np.clip(h_field + 0.65 * forward_slope + side_slope, 0.0, 1.0)

    edge_x = np.clip(np.minimum(x_m + hx, hx - x_m) / 0.6, 0.0, 1.0)
    edge_y = np.clip(np.minimum(y_m + hy, hy - y_m) / 0.6, 0.0, 1.0)
    edge_w = np.minimum(edge_x, edge_y)
    _MINE_H_CACHE = (1.0 - edge_w) * PAD_H + edge_w * h_out
    return _MINE_H_CACHE


def terrain_z_at(x, y, h_grid):
    nrow, ncol = h_grid.shape
    u = np.clip((x + HF_HX) / (2.0 * HF_HX), 0.0, 1.0) * (ncol - 1)
    v = np.clip((y + HF_HY) / (2.0 * HF_HY), 0.0, 1.0) * (nrow - 1)
    ix, iy = int(round(u)), int(round(v))
    return HF_BASE + HF_ELEV_MAX * float(h_grid[iy, ix])


def build_mine_extras_xml(seed=23):
    h_grid = make_mine_heights()
    rng = np.random.default_rng(seed + 400)
    parts = []

    ramp_x, ramp_y = 0.72, 0.0
    ramp_hz = 0.026
    ramp_z0 = terrain_z_at(ramp_x, ramp_y, h_grid)
    parts.append(
        f'<geom name="entry_ramp" contype="1" conaffinity="1" type="box" '
        f'pos="{ramp_x:.3f} {ramp_y:.3f} {ramp_z0 + ramp_hz:.3f}" size="0.26 0.68 {ramp_hz:.3f}" '
        f'euler="0 -0.30 0" rgba="0.49 0.40 0.29 1" friction="0.95 0.02 0.005"/>'
    )

    step_x, step_y = 1.25, 0.0
    step_hz = 0.032
    step_z0 = terrain_z_at(step_x, step_y, h_grid)
    parts.append(
        f'<geom name="small_step" contype="1" conaffinity="1" type="box" '
        f'pos="{step_x:.3f} {step_y:.3f} {step_z0 + step_hz:.3f}" size="0.18 0.70 {step_hz:.3f}" '
        f'rgba="0.54 0.43 0.30 1" friction="0.95 0.02 0.005"/>'
    )

    ledge_x, ledge_y = 2.10, 0.0
    ledge_hz = 0.042
    ledge_z0 = terrain_z_at(ledge_x, ledge_y, h_grid)
    parts.append(
        f'<geom name="raised_ledge" contype="1" conaffinity="1" type="box" '
        f'pos="{ledge_x:.3f} {ledge_y:.3f} {ledge_z0 + ledge_hz:.3f}" size="0.34 0.85 {ledge_hz:.3f}" '
        f'rgba="0.46 0.39 0.31 1" friction="0.95 0.02 0.005"/>'
    )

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
    return "\n    ".join(parts)


def build_xml(scene):
    leg_xml = ""
    hip_mounts_xml = ""
    for name, hx, hy, yaw in HIPS:
        yaw_rad = math.radians(yaw)
        hip_mounts_xml += (
            f'\n      <geom class="vis" type="mesh" mesh="hip" '
            f'pos="{hx:.4f} {hy:.4f} 0" euler="0 0 {yaw_rad:.6f}" rgba="0.65 0.65 0.68 1"/>'
        )
        leg_xml += f"""
    <body name="hip_{name}" pos="{hx:.4f} {hy:.4f} 0" euler="0 0 {yaw_rad:.6f}">
      <joint name="coxa_{name}" type="hinge" axis="0 0 1" range="-0.9 0.9" damping="0.05" armature="0.01"/>
      <geom class="vis" type="mesh" mesh="coxa" rgba="0.92 0.42 0.25 1"/>
      <geom class="col" type="capsule" fromto="0 0 0 {L1} 0 0" size="0.016" mass="{m_coxa}"/>
      <body name="femur_{name}" pos="{L1} 0 0">
        <joint name="femur_{name}" type="hinge" axis="0 -1 0" range="-1.4 1.4" damping="0.05" armature="0.01"/>
        <geom class="vis" type="mesh" mesh="femur" rgba="0.28 0.58 0.95 1"/>
        <geom class="col" type="capsule" fromto="0 0 0 {L2} 0 0" size="0.014" mass="{m_femur}"/>
        <body name="tibia_{name}" pos="{L2} 0 0">
          <joint name="tibia_{name}" type="hinge" axis="0 -1 0" range="-2.7 0.3" damping="0.05" armature="0.01"/>
          <geom class="vis" type="mesh" mesh="tibia" rgba="0.38 0.85 0.48 1"/>
          <geom class="col" type="capsule" fromto="0 0 0 {L3} 0 0" size="0.012" mass="{m_tibia}"/>
          <geom class="col" name="foot_{name}" type="sphere" pos="{L3} 0 0" size="0.013" mass="0.005"
                friction="1.2 0.02 0.005" rgba="0.95 0.38 0.15 1"/>
          <site name="ftouch_{name}" pos="{L3} 0 0" size="0.02" rgba="1 0 0 0.1"/>
        </body>
      </body>
    </body>"""

    act_xml = sens_xml = ""
    for name, *_ in HIPS:
        for j, tq in (("coxa", TQ_COXA), ("femur", TQ_FEMUR), ("tibia", TQ_TIBIA)):
            act_xml += (f'<position name="a_{j}_{name}" joint="{j}_{name}" kp="{KP}" kv="{KV}" '
                        f'forcerange="-{tq:.3f} {tq:.3f}"/>\n    ')
            sens_xml += f'<jointpos name="q_{j}_{name}" joint="{j}_{name}"/>\n    '
        sens_xml += f'<touch name="t_{name}" site="ftouch_{name}"/>\n    '

    ray_sites = ray_sens = ""
    for i, a in enumerate(RAY_ANGLES):
        o = RAY_ORIGIN
        ray_sites += (f'<site name="ray{i}" pos="{o[0]} {o[1]} {o[2]}" '
                      f'zaxis="{math.cos(a):.5f} 0 {math.sin(a):.5f}" size="0.004" rgba="0 1 0 0.3"/>\n      ')
        ray_sens += f'<rangefinder name="rf{i}" site="ray{i}" cutoff="1.2"/>\n    '

    terr = "" if scene == "mine" else (
        '<geom name="floor" contype="0" conaffinity="1" type="plane" size="50 50 0.1" rgba="0.36 0.34 0.31 1" friction="0.9"/>'
    )
    hf_asset = ""
    if scene in ("stair", "combo"):
        sx = 0.9 if scene == "stair" else 2.9
        terr += (f'\n    <geom name="step15" contype="0" conaffinity="1" type="box" pos="{sx + 4.0} 0 0.075" size="4.0 1.5 0.075" '
                 f'rgba="0.62 0.48 0.32 1" friction="1.0"/>')
    if scene in ("rough", "combo"):
        hf_asset = '<hfield name="rough" nrow="64" ncol="64" size="0.9 1.2 0.06 0.01"/>'
        terr += ('\n    <geom name="roughpatch" contype="0" conaffinity="1" type="hfield" hfield="rough" pos="1.2 0 0" '
                 'rgba="0.42 0.52 0.38 1" friction="1.0"/>')
    if scene == "mine":
        hf_asset = f'<hfield name="mine_hf" nrow="280" ncol="280" size="{HF_HX} {HF_HY} {HF_ELEV_MAX} {HF_BASE}"/>'
        terr += (
            '\n    <geom name="mine_ground" contype="0" conaffinity="1" type="hfield" hfield="mine_hf" '
            'pos="0 0 0" rgba="0.33 0.30 0.26 1" friction="0.9 0.02 0.005"/>\n    '
            + build_mine_extras_xml()
        )

    pad_z = HF_BASE + HF_ELEV_MAX * PAD_H
    start_z = pad_z + CFG["H_walk"] + 0.017

    return f"""
<mujoco model="hexapod_v2_mesh">
  <compiler angle="radian" meshdir="C:/mujoco_robot/meshes"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.26 0.26 0.28" diffuse="0.50 0.50 0.52" specular="0.10 0.10 0.10"/>
    <rgba haze="0.42 0.45 0.49 1"/>
  </visual>
  <default>
    <default class="vis">
      <geom contype="0" conaffinity="0" group="1" density="0"/>
    </default>
    <default class="col">
      <geom contype="1" conaffinity="0" group="3"/>
    </default>
  </default>
  <asset>
    <mesh name="body" file="body.stl" scale="0.001 0.001 0.001"/>
    <mesh name="hip" file="hip.stl" scale="0.001 0.001 0.001"/>
    <mesh name="coxa" file="coxa.stl" scale="0.001 0.001 0.001"/>
    <mesh name="femur" file="femur.stl" scale="0.001 0.001 0.001"/>
    <mesh name="tibia" file="tibia.stl" scale="0.001 0.001 0.001"/>
    {hf_asset}
  </asset>
  <worldbody>
    <light pos="0 0 4.5" dir="0 0 -1" diffuse="0.52 0.52 0.52" ambient="0.20 0.20 0.20"/>
    <light pos="2 -2 3.5" dir="-0.4 0.4 -0.8" diffuse="0.22 0.22 0.22"/>
    {terr}
    <body name="chassis" pos="0 0 {start_z:.4f}">
      <freejoint name="root"/>
      <geom class="vis" type="mesh" mesh="body" rgba="0.32 0.56 0.95 1"/>
      <geom class="col" name="body" type="box" pos="0 0 {BODY_T/2 - BELLY_BELOW_HIP}" size="{BODY_L/2} {BODY_W/2} {BODY_T/2}"
            mass="{m_body}" rgba="0.2 0.4 0.8 0.3"/>{hip_mounts_xml}
      <site name="imu" pos="0 0 0"/>
      {ray_sites}{leg_xml}
    </body>
  </worldbody>
  <actuator>
    {act_xml}
  </actuator>
  <sensor>
    <accelerometer name="acc" site="imu"/>
    <gyro name="gyro" site="imu"/>
    <framepos name="gt_pos" objtype="site" objname="imu"/>
    <framequat name="gt_quat" objtype="site" objname="imu"/>
    {sens_xml}{ray_sens}
  </sensor>
</mujoco>"""


def make_rough_heights(seed=3):
    rng = np.random.default_rng(seed)
    n = 64
    h = rng.random((n, n))
    k = np.ones(5) / 5
    for _ in range(2):
        h = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, h)
        h = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, h)
    h = (h - h.min()) / (h.max() - h.min())
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 6.0)
    return h * np.outer(ramp, ramp)


def leg_ik(p, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    xl, yl, zl = c * p[0] + s * p[1], -s * p[0] + c * p[1], p[2]
    q1 = math.atan2(yl, xl)
    r = math.hypot(xl, yl) - L1
    d = min(max(math.hypot(r, zl), abs(L2 - L3) + 1e-3), L2 + L3 - 1e-3)
    q3 = -math.acos((d * d - L2 * L2 - L3 * L3) / (2 * L2 * L3))
    q2 = math.atan2(zl, r) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    return q1, q2, q3


def leg_fk(q, hip_xy, yaw_deg):
    q1, q2, q3 = q
    r = L1 + L2 * math.cos(q2) + L3 * math.cos(q2 + q3)
    z = L2 * math.sin(q2) + L3 * math.sin(q2 + q3)
    a = math.radians(yaw_deg) + q1
    return np.array([r * math.cos(a), r * math.sin(a), z])


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class ImuFilter:
    def __init__(self):
        self.u = np.array([0.0, 0.0, 1.0])
        self.yaw = 0.0

    def update(self, acc, gyro, dt, alpha=0.03):
        self.u = self.u - dt * np.cross(gyro, self.u)
        a = acc / (np.linalg.norm(acc) + 1e-9)
        w = alpha if 0.7 < np.linalg.norm(acc) / 9.81 < 1.4 else 0.0
        self.u = (1 - w) * self.u + w * a
        self.u /= np.linalg.norm(self.u)
        self.yaw += float(np.dot(gyro, self.u)) * dt
        roll = math.atan2(self.u[1], self.u[2])
        pitch = math.asin(max(-1, min(1, self.u[0])))
        return roll, pitch


class HexController:
    def __init__(self, model, cfg=CFG, seed=0):
        self.m, self.cfg = model, cfg
        self.rng = np.random.default_rng(seed)
        self.imu = ImuFilter()
        self.legs = []
        for name, hx, hy, yaw in HIPS:
            self.legs.append(dict(
                name=name, hip=np.array([hx, hy, 0.0]), yaw=yaw, tripod=name in TRIPOD_A,
                qadr=[model.joint(f"{j}_{name}").qposadr[0] for j in ("coxa", "femur", "tibia")],
                aid=[model.actuator(f"a_{j}_{name}").id for j in ("coxa", "femur", "tibia")],
                touch=model.sensor(f"t_{name}").adr[0],
                z=-cfg["H_walk"], z_start=-cfg["H_walk"], latched=False, in_swing=False,
                nom=np.array([hx, hy, 0.0]) + cfg["R0"] * np.array([math.cos(math.radians(yaw)),
                                                                     math.sin(math.radians(yaw)), 0.0])))
        self.sadr = {n: model.sensor(n).adr[0] for n in ("acc", "gyro")}
        self.rf0 = model.sensor("rf0").adr[0]
        self.state, self.t_state = "WALK", 0.0
        self.phase, self.H = 0.0, cfg["H_walk"]
        self.e_p = self.e_r = 0.0
        self.h_lock = 0.0
        self.spread_seen = False
        self.settle_t = 0.0
        self.info = {}
        self.res = np.zeros((6, 3))
        self.res_lift = 0.0

    def perceive(self, data, contacts, u):
        c = self.cfg
        fz = []
        for lg in self.legs:
            q = [data.qpos[a] for a in lg["qadr"]]
            fz.append(float(u @ (lg["hip"] + leg_fk(q, lg["hip"], lg["yaw"]))))
        fz = np.array(fz)
        g0 = fz[contacts].mean() if contacts.any() else fz.mean()
        fs = fz[contacts] if contacts.sum() >= 2 else fz
        spread = fs.max() - fs.min()
        xh = np.array([1.0, 0, 0]) - u[0] * u
        xh /= np.linalg.norm(xh)
        h_ahead, d_obs, hits = 0.0, 9.9, []
        for i, a in enumerate(RAY_ANGLES):
            r = data.sensordata[self.rf0 + i]
            if r < 0:
                continue
            r += self.rng.normal(0, 0.004)
            p = RAY_ORIGIN + r * np.array([math.cos(a), 0, math.sin(a)])
            z, f = float(u @ p) - g0, float(p @ xh) - BODY_L / 2
            hits.append((f, z))
            if 0.0 < f < 0.5 and z > 0.03:
                h_ahead = max(h_ahead, z + 0.5 * r * math.radians(5))
                d_obs = min(d_obs, f)
        return g0, spread, h_ahead, d_obs, hits

    def step(self, data, dt):
        c = self.cfg
        acc = data.sensordata[self.sadr["acc"]:self.sadr["acc"] + 3] + self.rng.normal(0, 0.08, 3)
        gyr = data.sensordata[self.sadr["gyro"]:self.sadr["gyro"] + 3] + self.rng.normal(0, 0.01, 3) + 0.002
        roll, pitch = self.imu.update(acc, gyr, dt)
        u = self.imu.u
        contacts = np.array([data.sensordata[l["touch"]] > 0.3 for l in self.legs])
        g0, spread, h_ahead, d_obs, hits = self.perceive(data, contacts, u)

        self.t_state += dt
        st = self.state
        vx, T, H_t = c["walk_vx"], c["walk_T"], c["H_walk"]
        if st == "WALK":
            if h_ahead > c["obst_trigger_h"] and d_obs < c["obst_trigger_d"]:
                self._goto("APPROACH"); self.h_lock = h_ahead
        elif st == "APPROACH":
            self.h_lock = max(self.h_lock, h_ahead)
            vx, T = 0.08, 1.6
            if d_obs <= c["obst_stop_d"]:
                self._goto("RAISE")
        elif st == "RAISE":
            vx, H_t = 0.0, c["H_climb"]
            if self.t_state > 3.0:
                self._goto("CLIMB")
        elif st == "CLIMB":
            vx, T, H_t = c["climb_vx"], c["climb_T"], c["H_climb"]
            self.spread_seen |= spread > 0.08
            if self.spread_seen and spread < 0.045:
                self.settle_t += dt
            else:
                self.settle_t = 0.0
            if self.settle_t > 1.0 and self.t_state > 6:
                self._goto("WALK"); self.spread_seen = False; self.h_lock = 0.0
        if st == "WALK" and h_ahead > 0:
            vx *= 0.8
        lift = max(c["lift_min"], max(self.h_lock, h_ahead) + c["lift_margin"])
        lift = float(np.clip(lift + self.res_lift, 0.03, 0.22))

        wz = -c["k_yaw"] * self.imu.yaw
        self.H += np.clip(H_t - self.H, -0.02 * dt, 0.02 * dt) if st in ("RAISE", "CLIMB", "WALK") else 0

        self.e_p = float(np.clip(self.e_p + c["k_level"] * u[0] * dt, -0.7, 0.7))
        self.e_r = float(np.clip(self.e_r + c["k_level"] * u[1] * dt, -0.7, 0.7))

        if vx > 1e-4 or any(l["in_swing"] for l in self.legs):
            self.phase = (self.phase + dt / T) % 1.0
        for k, lg in enumerate(self.legs):
            ph = (self.phase + (0.0 if lg["tripod"] else 0.5)) % 1.0
            nom = lg["nom"]
            S = np.array([vx - wz * nom[1], wz * nom[0]]) * (T * 0.5)
            level = self.e_p * lg["hip"][0] + self.e_r * lg["hip"][1]
            if ph < 0.5 and vx > 1e-4:
                s = ph / 0.5
                if not lg["in_swing"]:
                    lg["in_swing"], lg["latched"], lg["z_start"] = True, False, lg["z"]
                xo = S * (-0.5 + smooth((s - 0.15) / 0.75))
                if not lg["latched"]:
                    probe = 0.05 * smooth((s - 0.6) / 0.4)
                    land = -self.H - probe
                    z = lg["z_start"] + (land - lg["z_start"]) * smooth((s - 0.2) / 0.8) \
                        + lift * math.sin(math.pi * s) ** 1.0
                    if s > 0.55 and contacts[k] and (s > 0.7 or lg["z"] > land + 0.01):
                        lg["latched"] = True
                    lg["z"] = z
            else:
                lg["in_swing"] = False
                u_st = ((ph - 0.5) / 0.5) if ph >= 0.5 else 0.0
                xo = S * (0.5 - u_st) if vx > 1e-4 else np.zeros(2)
                lg["z"] += float(np.clip(-self.H - lg["z"], -0.05 * dt, 0.05 * dt))
            tgt = np.array([nom[0] + xo[0], nom[1] + xo[1], lg["z"] + level]) + self.res[k]
            q = leg_ik(tgt - lg["hip"], lg["yaw"])
            for aid, qi in zip(lg["aid"], q):
                data.ctrl[aid] = qi

        self.info = dict(state=self.state, h=h_ahead, d=d_obs, spread=spread, lift=lift,
                         roll=roll, pitch=pitch, yaw=self.imu.yaw, H=self.H, contacts=contacts.copy())

    def _goto(self, s):
        self.state, self.t_state = s, 0.0
        print(f"  [controller] -> {s}")

    def init_pose(self, data):
        for lg in self.legs:
            tgt = lg["nom"] + np.array([0, 0, -self.cfg["H_walk"]])
            q = leg_ik(tgt - lg["hip"], lg["yaw"])
            for a, aid, qi in zip(lg["qadr"], lg["aid"], q):
                data.qpos[a] = qi
                data.ctrl[aid] = qi


def total_mass(model):
    return float(np.sum(model.body_mass))


def run(scene="mine", T_end=60.0, view=False, plot=False, seed=0):
    model = mujoco.MjModel.from_xml_string(build_xml(scene))
    if scene in ("rough", "combo"):
        model.hfield_data[:] = make_rough_heights().flatten()
    elif scene == "mine":
        model.hfield_data[:] = make_mine_heights().flatten()
    data = mujoco.MjData(model)
    ctl = HexController(model, seed=seed)
    ctl.init_pose(data)
    mujoco.mj_forward(model, data)
    print(f"Scene={scene}  nmesh={model.nmesh}  ngeom={model.ngeom}  total mass={total_mass(model):.3f} kg")

    dt_c = 0.01
    log = {k: [] for k in ("t", "x", "y", "z", "roll", "pitch", "yaw", "ax", "ay", "az", "gx", "gy", "gz",
                           "h", "d", "state", "contacts", "roll_gt", "pitch_gt")}
    states = ["WALK", "APPROACH", "RAISE", "CLIMB"]
    viewer = None
    if view:
        from mujoco import viewer as mjv
        viewer = mjv.launch_passive(model, data)

    t_next = 0.0
    while data.time < T_end:
        if data.time >= t_next:
            ctl.step(data, dt_c)
            t_next += dt_c
            i = ctl.info
            qw = data.sensor("gt_quat").data
            R = np.zeros(9); mujoco.mju_quat2Mat(R, qw); R = R.reshape(3, 3)
            log["t"].append(data.time)
            for k, v in zip("xyz", data.sensor("gt_pos").data):
                log[k].append(v)
            log["roll"].append(math.degrees(i["roll"])); log["pitch"].append(math.degrees(i["pitch"]))
            log["yaw"].append(math.degrees(i["yaw"]))
            log["roll_gt"].append(math.degrees(math.atan2(R[2, 1], R[2, 2])))
            log["pitch_gt"].append(math.degrees(-math.asin(R[2, 0])))
            for k, v in zip(("ax", "ay", "az"), data.sensor("acc").data): log[k].append(v)
            for k, v in zip(("gx", "gy", "gz"), data.sensor("gyro").data): log[k].append(v)
            log["h"].append(i["h"] * 100); log["d"].append(min(i["d"], 1.0) * 100)
            log["state"].append(states.index(i["state"])); log["contacts"].append(i["contacts"].sum())
            if abs(log["roll_gt"][-1]) > 70 or abs(log["pitch_gt"][-1]) > 70:
                print("  !! robot flipped over, stopping"); break
        mujoco.mj_step(model, data)
        if viewer is not None:
            if not viewer.is_running(): break
            if int(data.time / model.opt.timestep) % 8 == 0:
                viewer.sync(); time.sleep(model.opt.timestep * 6)

    log = {k: np.array(v) for k, v in log.items()}
    print(f"Final x={log['x'][-1]:.2f} m, z={log['z'][-1]:.3f} m, max |roll|={np.abs(log['roll_gt']).max():.1f} deg, "
          f"max |pitch|={np.abs(log['pitch_gt']).max():.1f} deg")
    if plot:
        make_plots(log, scene)
    return log


def make_plots(L, scene):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    ax[0, 0].plot(L["t"], L["x"], label="x"); ax[0, 0].plot(L["t"], L["z"], label="z (chassis)")
    ax[0, 0].set_ylabel("m"); ax[0, 0].legend(); ax[0, 0].set_title(f"Chassis position ({scene})")
    ax[0, 1].plot(L["t"], L["state"], drawstyle="steps"); ax[0, 1].set_yticks(range(4))
    ax[0, 1].set_yticklabels(["WALK", "APPROACH", "RAISE", "CLIMB"]); ax[0, 1].set_title("Controller state")
    ax[1, 0].plot(L["t"], L["roll_gt"], label="roll truth"); ax[1, 0].plot(L["t"], L["roll"], "--", label="roll IMU filter")
    ax[1, 0].set_ylabel("deg"); ax[1, 0].legend()
    ax[1, 1].plot(L["t"], L["pitch_gt"], label="pitch truth"); ax[1, 1].plot(L["t"], L["pitch"], "--", label="pitch IMU filter")
    ax[1, 1].legend()
    ax[2, 0].plot(L["t"], L["ax"], label="ax"); ax[2, 0].plot(L["t"], L["ay"], label="ay")
    ax[2, 0].plot(L["t"], L["az"], label="az"); ax[2, 0].set_ylabel("m/s^2"); ax[2, 0].legend(); ax[2, 0].set_title("Accelerometer")
    ax[2, 1].plot(L["t"], L["gx"], label="gx"); ax[2, 1].plot(L["t"], L["gy"], label="gy")
    ax[2, 1].plot(L["t"], L["gz"], label="gz"); ax[2, 1].set_ylabel("rad/s"); ax[2, 1].legend(); ax[2, 1].set_title("Gyro")
    ax[3, 0].plot(L["t"], L["h"], label="obstacle height ahead [cm]"); ax[3, 0].plot(L["t"], L["d"], label="distance [cm]")
    ax[3, 0].legend(); ax[3, 0].set_xlabel("t [s]")
    ax[3, 1].plot(L["t"], L["contacts"], drawstyle="steps"); ax[3, 1].set_title("Feet in contact"); ax[3, 1].set_xlabel("t [s]")
    plt.tight_layout(); plt.savefig("hexapod_run.png", dpi=110); print("saved hexapod_run.png")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="mine", choices=["flat", "stair", "rough", "combo", "mine"])
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--noplot", action="store_true")
    a = ap.parse_args()
    run(a.scene, a.time, a.view, not a.noplot)