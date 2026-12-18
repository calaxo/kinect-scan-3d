"""Fabrique les surfaces en triangles (maillage) d'un modèle déjà calculé, pour les modes « lignes » et « solide » du rejeu.

    python maillage.py /scans/<dossier> --nom <modele> [--triangles 350000] [--lisse]

Refond les images du modèle (trajectoire-<modele>.json, etats, images) dans le même volume que refondre.py, puis en tire la
surface (marching cubes d'Open3D), allégée à --triangles triangles. Avec --lisse : la surface est en plus lissée (Taubin),
ce qui bouche les petits trous et adoucit le bruit (mode « solide » plus propre, moins fidèle).
Écrit <modele>-maillage.bin : en-tête <III (sommets, triangles, 1), sommets int16 mm (repère de la page : y vers le haut),
couleurs uint8, normales int8, triangles uint32.
"""
import json, os, struct, sys, time
import numpy as np
import open3d as o3d
import open3d.core as o3c


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "scan"); cible = arg("--triangles", 350000, int)
    suf = "" if nom == "scan" else "-" + nom
    t0 = time.time()
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + suf + ".json")))]
    etats = json.load(open(os.path.join(d, "etats" + suf + ".json")))
    origine = json.load(open(os.path.join(d, "images" + suf + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + suf + ".json"), encoding="utf-8"))
    n = min(len(poses), len(etats), len(origine))
    racine = os.path.dirname(d)
    voxel, dmax = float(prog.get("voxel_m", 0.01)), 3.5
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    intr = o3c.Tensor(np.array([[K[0], 0, K[6]], [0, K[4], K[7]], [0, 0, 1]], dtype=np.float64))
    app = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.uint16, o3c.uint16), ((1), (1), (3)), voxel, 16, 50000, app)
    for i in range(n):
        if etats[i] == 0 or poses[i] is None:
            continue
        b = os.path.join(racine, origine[i][0])
        prof = o3d.t.io.read_image(os.path.join(b, "depth", "%06d.png" % origine[i][1])).to(app)
        coul = o3d.t.io.read_image(os.path.join(b, "color", "%06d.jpg" % origine[i][1])).to(app)
        ext = o3c.Tensor(np.linalg.inv(np.array(poses[i])))
        vbg.integrate(vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, dmax), prof, coul, intr, intr, ext, 1000.0, dmax)
    print("fondu :", round(time.time() - t0), "s", flush=True)
    ecrire(vbg.extract_triangle_mesh(3.0).to_legacy(), os.path.join(d, nom), cible, "--lisse" in sys.argv)
    print("fini en", round(time.time() - t0), "s", flush=True)


def ecrire(m, base, cible=350000, lisse=False):
    """Nettoie, allège (et lisse si demandé) une surface Open3D, puis l'écrit au format de la page : <base>-maillage[-lisse].bin"""
    t0 = time.time()
    print("surface brute :", len(m.triangles), "triangles", flush=True)
    m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    ids, nb, _ = m.cluster_connected_triangles(); ids, nb = np.asarray(ids), np.asarray(nb)
    m.remove_triangles_by_mask(nb[ids] < 200); m.remove_unreferenced_vertices()
    if len(m.triangles) > cible:
        m = m.simplify_quadric_decimation(cible)
    if lisse:
        m = m.filter_smooth_taubin(10)
    m.compute_vertex_normals()
    v = np.asarray(m.vertices) * np.array([1, -1, 1]); nr = np.asarray(m.vertex_normals) * np.array([1, -1, 1])
    c = np.asarray(m.vertex_colors)
    if c.size and c.max() > 1.5:
        c = c / 255.0
    if not c.size:
        c = np.full((len(v), 3), 0.7)
    t = np.asarray(m.triangles).astype("<u4")
    sortie = base + ("-maillage-lisse.bin" if lisse else "-maillage.bin")
    with open(sortie, "wb") as f:
        f.write(struct.pack("<III", len(v), len(t), 1))
        f.write(np.clip(v * 1000, -32000, 32000).astype("<i2").tobytes())
        f.write((np.clip(c, 0, 1) * 255).astype(np.uint8).tobytes())
        f.write(np.clip(nr * 127, -127, 127).astype(np.int8).tobytes())
        f.write(t.tobytes())
    print(sortie, len(v), "sommets,", len(t), "triangles,", round(os.path.getsize(sortie) / 1e6, 1), "Mo,", round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    main()
