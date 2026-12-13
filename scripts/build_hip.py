import trimesh, numpy as np, glob, os

shells = r"C:\mujoco_robot\meshes\leg_shells"
out = r"C:\mujoco_robot\meshes"

def center(path):
    b = trimesh.load(path, force="mesh").bounds
    return (b[0] + b[1]) / 2

h4 = center(os.path.join(shells, "s004.stl"))
h74 = center(os.path.join(shells, "s074.stl"))
origin = np.array([h4[0], 0.0, h74[2]])   # coxa axis, same as the leg links

src = glob.glob(r"C:\Users\Dell\Downloads\Hexapod*.stl")[0]
print("Loading (about a minute)...")
m = trimesh.load(src)
c = m.triangles_center
keep = np.where((c[:, 0] > 50) & (np.abs(c[:, 1]) < 80))[0]
sub = m.submesh([keep], append=True)
parts = sub.split(only_watertight=False)
print(len(parts), "pieces found")

pick = []
for p in parts:
    b = p.bounds
    if (len(p.faces) >= 1000 and b[0][0] >= 60 and b[1][0] <= 140
            and b[0][1] >= -30 and b[1][1] <= 30
            and b[0][2] >= 183 and b[1][2] <= 233):
        pick.append(p)
        print("included", len(p.faces), "faces", b.round().astype(int).tolist())

hip = trimesh.util.concatenate(pick)
hip = trimesh.Trimesh(hip.vertices - origin, hip.faces, process=False)
hip.export(os.path.join(out, "hip.stl"))
print("hip.stl", len(hip.faces), "faces", hip.bounds.round().astype(int).tolist())