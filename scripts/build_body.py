import trimesh, numpy as np, glob, os

shells = r"C:\mujoco_robot\meshes\leg_shells"
out = r"C:\mujoco_robot\meshes"
TARGET = 12000   # max faces for the body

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

h74 = trimesh.load(os.path.join(shells, "s074.stl"), force="mesh")
z0 = float(h74.bounds[:, 2].mean())
print("Hip plane height z0 = %.1f mm" % z0)

src = glob.glob(r"C:\Users\Dell\Downloads\Hexapod*.stl")[0]
print("Loading (about a minute)...")
m = trimesh.load(src)
c = m.triangles_center
keep = np.where((c[:, 2] > 165) & (c[:, 2] < 250))[0]
band = m.submesh([keep], append=True)
del m, c
print("Splitting", len(band.faces), "faces (a few minutes)...")
parts = band.split(only_watertight=False)
print(len(parts), "pieces found")

# six coxa horns -> hip positions, shown in the model frame (CAD turned +90 deg about Z)
hips = []
for p in parts:
    b = p.bounds
    if 11000 <= len(p.faces) <= 14000 and b[0][2] > 228 and b[1][2] < 242:
        cc = (b[0] + b[1]) / 2
        hips.append((-cc[1] / 1000.0, cc[0] / 1000.0))
hips.sort(key=lambda h: (-h[1], -h[0]))
print("Coxa horns found:", len(hips), "(expected 6)")
for h in hips:
    print("  hip x = %.4f m, y = %.4f m" % h)

# body pieces: plates, spacers, sensor box
pick = []
for p in parts:
    b = p.bounds
    if (len(p.faces) >= 200 and np.abs(b[:, 0]).max() <= 105
            and np.abs(b[:, 1]).max() <= 135 and b[0][2] >= 170 and b[1][2] <= 245):
        pick.append(p)
        print("body piece", len(p.faces), "faces", b.round().astype(int).tolist())

body = trimesh.util.concatenate(pick)
v = body.vertices - np.array([0.0, 0.0, z0])
v = np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])    # +90 deg about Z
body = trimesh.Trimesh(v, body.faces, process=False)
n0 = len(body.faces)
for cell in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    s = cluster(body, cell)
    if len(s.faces) <= TARGET:
        break
s.export(os.path.join(out, "body.stl"))
print("body.stl", n0, "->", len(s.faces), "faces (cell %.1f mm)" % cell,
      "bounds (mm):", s.bounds.round().astype(int).tolist())