import trimesh, numpy as np, glob, os

src = glob.glob(r"C:\Users\Dell\Downloads\Hexapod*.stl")[0]
print("Loading", src, "(this can take a minute)")
m = trimesh.load(src)
print("Loaded", len(m.faces), "faces")

c = m.triangles_center
keep = np.where((c[:, 0] > 95) & (np.abs(c[:, 1]) < 70))[0]
leg = m.submesh([keep], append=True)
print("Cropped to", len(leg.faces), "faces, splitting into pieces...")

parts = leg.split(only_watertight=False)
out = r"C:\mujoco_robot\meshes\leg_shells"
os.makedirs(out, exist_ok=True)

rows = []
for i, p in enumerate(parts):
    p.export(os.path.join(out, f"s{i:03d}.stl"))
    b = p.bounds.round().astype(int).ravel().tolist()
    rows.append((b[0], i, len(p.faces), b))
rows.sort()

print("index faces [xmin, ymin, zmin, xmax, ymax, zmax] in mm")
small = 0
for _, i, n, b in rows:
    if max(b[3] - b[0], b[4] - b[1], b[5] - b[2]) < 15:
        small += 1
        continue
    print(i, n, b)
print(small, "small pieces (screws etc.) not listed, total pieces:", len(parts))