import trimesh, glob, os

base = r"C:\mujoco_robot\meshes"
for link in ["body", "coxa", "femur", "tibia"]:
    for f in sorted(glob.glob(os.path.join(base, link + "_parts", "*.stl"))):
        m = trimesh.load(f)
        print(os.path.basename(f), len(m.faces), m.bounds.round().astype(int).tolist())

for f in glob.glob(r"C:\Users\Dell\Downloads\Hexapod*.stl"):
    w = trimesh.load(f)
    print("WHOLE ROBOT", len(w.faces), w.bounds.round().astype(int).tolist())