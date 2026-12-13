#!/usr/bin/env python3
"""
Hexapod_v2 physics model (MuJoCo) - IMU, terrain sensing, stair (15 cm) + rough terrain climbing.

    pip install mujoco numpy matplotlib
    python hexapod_sim.py --scene combo            # headless run + plots
    python hexapod_sim.py --scene stair --view     # live 3D viewer
    scenes: flat | stair | rough | combo

Frame: x forward, y left, z up. SI units (m, kg, N, rad).
Numbers marked [STEP] were measured from Hexapod_v2.step.
"""
import argparse, math, time
import numpy as np
import mujoco

# ============================ PARAMETERS =====================================
L1, L2, L3 = 0.05, 0.10, 0.15            # coxa / femur / tibia  [m]
BODY_L, BODY_W, BODY_T = 0.25, 0.20, 0.065   # chassis (plates z=175..240 mm in STEP)
BELLY_BELOW_HIP = 0.035                  # [STEP] hip plane ~35 mm above belly
RHO = 1150.0                             # PA-CF 1.15 g/cm3 -> kg/m3
# volumes from STEP solids [cm3]. Whole STEP = 2719 cm3 -> 3.13 kg at 1.15 g/cm3
V_BODY = 568.7                           # bottom + top plate
V_COXA, V_FEMUR, V_TIBIA = 111.2, 119.4, 127.4   # per leg (brackets + servo solids)
EXTRA_BODY_KG = 0.6                      # battery, Pi, driver boards, camera, sensor (edit!)
m_body = V_BODY * 1e-6 * RHO + EXTRA_BODY_KG
m_coxa, m_femur, m_tibia = (v * 1e-6 * RHO for v in (V_COXA, V_FEMUR, V_TIBIA))

# servo model (30 kg.cm coxa/tibia, 40 kg.cm femur)  1 kg.cm = 0.0981 Nm
TQ_COXA, TQ_FEMUR, TQ_TIBIA = 30 * 0.0981, 40 * 0.0981, 30 * 0.0981
KP, KV = 45.0, 1.2                       # position gain [Nm/rad], velocity damping

# hips: name, x, y, yaw   (chamfered rectangle: corners at 45 deg, centre legs 90 deg)
HIPS = [("L1", 0.105, 0.085, 45), ("L2", 0.0, 0.10, 90), ("L3", -0.105, 0.085, 135),
        ("R1", 0.105, -0.085, -45), ("R2", 0.0, -0.10, -90), ("R3", -0.105, -0.085, -135)]
TRIPOD_A = {"L1", "R2", "L3"}            # swing together; other tripod is B

# sensing
RAY_ANGLES = np.deg2rad(np.arange(25, -61, -5))   # vertical fan on the chassis front
RAY_ORIGIN = np.array([BODY_L / 2, 0.0, -0.025])

CFG = dict(
    H_walk=0.15, H_climb=0.185,          # hip height above stance feet
    R0=0.20,                             # nominal foot reach from hip axis
    walk_vx=0.12, walk_T=1.2,            # tripod cycle time
    climb_vx=0.06, climb_T=2.4,
    lift_min=0.05, lift_margin=0.05,
    obst_trigger_h=0.07,                 # obstacles above this need the climb routine
    obst_trigger_d=0.35, obst_stop_d=0.14,
    k_level=3.0, k_yaw=1.2,
)


# ============================ MODEL (MJCF) ===================================
def build_xml(scene):
    leg_xml = ""
    for name, hx, hy, yaw in HIPS:
        leg_xml += f"""
    <body name="hip_{name}" pos="{hx} {hy} 0" euler="0 0 {math.radians(yaw):.6f}">
      <joint name="coxa_{name}" type="hinge" axis="0 0 1" range="-0.9 0.9" damping="0.05" armature="0.01"/>
      <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.016" mass="{m_coxa}" rgba="0.2 0.2 0.2 1"/>
      <body name="femur_{name}" pos="{L1} 0 0">
        <joint name="femur_{name}" type="hinge" axis="0 -1 0" range="-1.4 1.4" damping="0.05" armature="0.01"/>
        <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.014" mass="{m_femur}" rgba="0.15 0.15 0.15 1"/>
        <body name="tibia_{name}" pos="{L2} 0 0">
          <joint name="tibia_{name}" type="hinge" axis="0 -1 0" range="-2.7 0.3" damping="0.05" armature="0.01"/>
          <geom type="capsule" fromto="0 0 0 {L3} 0 0" size="0.012" mass="{m_tibia}" rgba="0.1 0.1 0.1 1"/>
          <geom name="foot_{name}" type="sphere" pos="{L3} 0 0" size="0.013" mass="0.005"
                friction="1.2 0.02 0.005" rgba="0.9 0.3 0.1 1"/>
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

    # ---------------- terrain ----------------
    terr = '<geom name="floor" contype="0" conaffinity="1" type="plane" size="20 6 0.1" rgba="0.55 0.58 0.6 1" friction="1.0"/>'
    hf_asset = ""
    if scene in ("stair", "combo"):
        sx = 0.9 if scene == "stair" else 2.9
        terr += (f'\n    <geom name="step15" contype="0" conaffinity="1" type="box" pos="{sx + 4.0} 0 0.075" size="4.0 1.5 0.075" '
                 f'rgba="0.7 0.5 0.3 1" friction="1.0"/>')
    if scene in ("rough", "combo"):
        hf_asset = '<hfield name="rough" nrow="64" ncol="64" size="0.9 1.2 0.06 0.01"/>'
        terr += ('\n    <geom name="roughpatch" contype="0" conaffinity="1" type="hfield" hfield="rough" pos="1.2 0 0" '
                 'rgba="0.45 0.55 0.4 1" friction="1.0"/>')

    return f"""
<mujoco model="hexapod_v2">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <default><geom contype="1" conaffinity="0"/></default>
  <asset>{hf_asset}</asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    {terr}
    <body name="chassis" pos="0 0 {CFG['H_walk'] + 0.017}">
      <freejoint name="root"/>
      <geom name="body" type="box" pos="0 0 {BODY_T/2 - BELLY_BELOW_HIP}" size="{BODY_L/2} {BODY_W/2} {BODY_T/2}"
            mass="{m_body}" rgba="0.2 0.4 0.8 1"/>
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
    """Normalised 0..1 bumps (peak height = hfield elevation size, 6 cm), flat at the edges."""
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


# ============================ KINEMATICS =====================================
def leg_ik(p, yaw_deg):
    """p = foot position relative to hip (body frame). Returns coxa, femur, tibia angles."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    xl, yl, zl = c * p[0] + s * p[1], -s * p[0] + c * p[1], p[2]
    q1 = math.atan2(yl, xl)
    r = math.hypot(xl, yl) - L1
    d = min(max(math.hypot(r, zl), abs(L2 - L3) + 1e-3), L2 + L3 - 1e-3)
    q3 = -math.acos((d * d - L2 * L2 - L3 * L3) / (2 * L2 * L3))
    q2 = math.atan2(zl, r) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    return q1, q2, q3


def leg_fk(q, hip_xy, yaw_deg):
    """Foot position relative to hip in body frame."""
    q1, q2, q3 = q
    r = L1 + L2 * math.cos(q2) + L3 * math.cos(q2 + q3)
    z = L2 * math.sin(q2) + L3 * math.sin(q2 + q3)
    a = math.radians(yaw_deg) + q1
    return np.array([r * math.cos(a), r * math.sin(a), z])


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ============================ IMU FILTER =====================================
class ImuFilter:
    """Complementary filter -> gravity ('up') vector in body frame + yaw angle."""
    def __init__(self):
        self.u = np.array([0.0, 0.0, 1.0])
        self.yaw = 0.0

    def update(self, acc, gyro, dt, alpha=0.03):
        self.u = self.u - dt * np.cross(gyro, self.u)       # propagate with gyro
        a = acc / (np.linalg.norm(acc) + 1e-9)
        w = alpha if 0.7 < np.linalg.norm(acc) / 9.81 < 1.4 else 0.0   # trust accel when quasi-static
        self.u = (1 - w) * self.u + w * a
        self.u /= np.linalg.norm(self.u)
        self.yaw += float(np.dot(gyro, self.u)) * dt        # yaw rate about world-up
        roll = math.atan2(self.u[1], self.u[2])
        pitch = math.asin(max(-1, min(1, self.u[0])))        # + = nose up
        return roll, pitch


# ============================ CONTROLLER =====================================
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
        self.res = np.zeros((6, 3))      # RL residual: per-foot xyz offset [m]
        self.res_lift = 0.0              # RL residual: extra swing height [m]

    # ---------- perception ----------
    def perceive(self, data, contacts, u):
        c = self.cfg
        fz = []
        for lg in self.legs:
            q = [data.qpos[a] for a in lg["qadr"]]
            fz.append(float(u @ (lg["hip"] + leg_fk(q, lg["hip"], lg["yaw"]))))
        fz = np.array(fz)
        g0 = fz[contacts].mean() if contacts.any() else fz.mean()
        fs = fz[contacts] if contacts.sum() >= 2 else fz
        spread = fs.max() - fs.min()          # height spread of the feet actually on the ground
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

    # ---------- main step ----------
    def step(self, data, dt):
        c = self.cfg
        acc = data.sensordata[self.sadr["acc"]:self.sadr["acc"] + 3] + self.rng.normal(0, 0.08, 3)
        gyr = data.sensordata[self.sadr["gyro"]:self.sadr["gyro"] + 3] + self.rng.normal(0, 0.01, 3) + 0.002
        roll, pitch = self.imu.update(acc, gyr, dt)
        u = self.imu.u
        contacts = np.array([data.sensordata[l["touch"]] > 0.3 for l in self.legs])
        g0, spread, h_ahead, d_obs, hits = self.perceive(data, contacts, u)

        # ---- state machine ----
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
        lift = float(np.clip(lift + self.res_lift, 0.03, 0.22))   # RL residual: extra swing height

        # heading hold + body height slew
        wz = -c["k_yaw"] * self.imu.yaw
        self.H += np.clip(H_t - self.H, -0.02 * dt, 0.02 * dt) if st in ("RAISE", "CLIMB", "WALK") else 0

        # ---- IMU body levelling (integral on slope of chassis) ----
        self.e_p = float(np.clip(self.e_p + c["k_level"] * u[0] * dt, -0.7, 0.7))
        self.e_r = float(np.clip(self.e_r + c["k_level"] * u[1] * dt, -0.7, 0.7))

        # ---- gait ----
        if vx > 1e-4 or any(l["in_swing"] for l in self.legs):
            self.phase = (self.phase + dt / T) % 1.0
        for k, lg in enumerate(self.legs):
            ph = (self.phase + (0.0 if lg["tripod"] else 0.5)) % 1.0
            nom = lg["nom"]
            S = np.array([vx - wz * nom[1], wz * nom[0]]) * (T * 0.5)    # body travel in one stance
            level = self.e_p * lg["hip"][0] + self.e_r * lg["hip"][1]
            if ph < 0.5 and vx > 1e-4:                                    # ---- SWING ----
                s = ph / 0.5
                if not lg["in_swing"]:
                    lg["in_swing"], lg["latched"], lg["z_start"] = True, False, lg["z"]
                xo = S * (-0.5 + smooth((s - 0.15) / 0.75))
                if not lg["latched"]:
                    probe = 0.05 * smooth((s - 0.6) / 0.4)
                    land = -self.H - probe
                    z = lg["z_start"] + (land - lg["z_start"]) * smooth((s - 0.2) / 0.8) \
                        + (lift + max(0.0, lg["z_start"] - land) * 0) * math.sin(math.pi * s) ** 1.0
                    if s > 0.55 and contacts[k] and (s > 0.7 or lg["z"] > land + 0.01):
                        lg["latched"] = True
                    lg["z"] = z
            else:                                                         # ---- STANCE ----
                lg["in_swing"] = False
                u_st = ((ph - 0.5) / 0.5) if ph >= 0.5 else 0.0
                xo = S * (0.5 - u_st) if vx > 1e-4 else np.zeros(2)
                # relax stance height toward nominal -> pushes chassis up/down over obstacles
                lg["z"] += float(np.clip(-self.H - lg["z"], -0.05 * dt, 0.05 * dt))
            tgt = np.array([nom[0] + xo[0], nom[1] + xo[1], lg["z"] + level]) + self.res[k]   # RL residual: foot offset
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


# ============================ MAIN ===========================================
def total_mass(model):
    return float(np.sum(model.body_mass))


def run(scene="combo", T_end=60.0, view=False, plot=True, seed=0):
    model = mujoco.MjModel.from_xml_string(build_xml(scene))
    if scene in ("rough", "combo"):
        model.hfield_data[:] = make_rough_heights().flatten()
    data = mujoco.MjData(model)
    ctl = HexController(model, seed=seed)
    ctl.init_pose(data)
    mujoco.mj_forward(model, data)
    print(f"Scene={scene}  total mass={total_mass(model):.2f} kg  (chassis {m_body:.2f} kg, "
          f"leg {m_coxa+m_femur+m_tibia:.3f} kg x6, PA-CF {RHO/1000:.2f} g/cm3)")

    dt_c = 0.01
    n_sub = int(round(dt_c / model.opt.timestep))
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
    ap.add_argument("--scene", default="combo", choices=["flat", "stair", "rough", "combo"])
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--noplot", action="store_true")
    a = ap.parse_args()
    run(a.scene, a.time, a.view, not a.noplot)