import trimesh, numpy as np, math, os

shells = r"C:\mujoco_robot\meshes\leg_shells"
out = r"C:\mujoco_robot\meshes"
TARGET = 8000  # max faces per link

def load(i):
    return trimesh.load(os.path.join(shells, f"s{i:03d}.stl"), force="mesh")

def center(i):
    b = load(i).bounds
    return (b[0] + b[1]) / 2

def cluster(m, cell):
    v, f = m.vertices, m.faces
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    sums = np.zeros((n, 3))
    np.add.at(sums, inv, v)
    newv = sums / np.bincount(inv, minlength=n)[:, None]
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    s = trimesh.Trimesh(newv, nf[ok], process=True)
    s.remove_unreferenced_vertices()
    return s

# joint axes from the horn centres
c_h, f_h, t_h = center(4), center(74), center(79)
z0 = f_h[2]
coxa_o = np.array([c_h[0], 0.0, z0])
femur_o = np.array([f_h[0], 0.0, z0])
tibia_o = np.array([t_h[0], 0.0, z0])
print("L1 coxa  (expect ~50):  %.1f mm" % (femur_o[0] - coxa_o[0]))
print("L2 femur (expect ~100): %.1f mm" % (tibia_o[0] - femur_o[0]))

foot = center(5) - tibia_o
foot[1] = 0.0
L3 = math.hypot(foot[0], foot[2])
alpha = -math.atan2(foot[2], foot[0])
print("L3 tibia (expect ~150): %.1f mm, tibia turned by %.1f deg" % (L3, math.degrees(alpha)))

def to_local(m, origin, a=0.0):
    v = m.vertices - origin
    if a:
        x, z = v[:, 0].copy(), v[:, 2].copy()
        c, s = math.cos(a), math.sin(a)
        v[:, 0] = x * c - z * s
        v[:, 2] = x * s + z * c
    return trimesh.Trimesh(v, m.faces, process=False)

links = [("coxa", [4, 71, 49, 73], coxa_o, 0.0),
         ("femur", [47, 48, 74, 75, 78], femur_o, 0.0),
         ("tibia", [79, 76, 26, 5], tibia_o, alpha)]

for name, idx, o, a in links:
    m = trimesh.util.concatenate([load(i) for i in idx])
    m = to_local(m, o, a)
    n0 = len(m.faces)
    for cell in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
        s = cluster(m, cell)
        if len(s.faces) <= TARGET:
            break
    s.export(os.path.join(out, name + ".stl"))
    print(name, n0, "->", len(s.faces), "faces (cell %.1f mm)" % cell,
          "bounds:", s.bounds.round().astype(int).tolist())