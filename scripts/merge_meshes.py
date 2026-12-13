import trimesh, glob, os

base = r"C:\mujoco_robot\meshes"
for link in ["body", "coxa", "femur", "tibia"]:
    files = sorted(glob.glob(os.path.join(base, link + "_parts", "*.stl")))
    if not files:
        print(link, "-> no files found")
        continue
    m = trimesh.util.concatenate([trimesh.load(f) for f in files])
    m.export(os.path.join(base, link + ".stl"))
    print(link, len(files), "parts,", len(m.faces), "faces, bounds (mm):", m.bounds.round(1).tolist())