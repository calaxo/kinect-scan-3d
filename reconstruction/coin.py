"""Pourquoi l'angle mur-plafond sort arrondi (question de l'auteur) ? On mesure l'arrondi dans une image brute seule
(effet du capteur) et dans des fusions avec différentes épaisseurs de la bande de fusion (effet du calcul).

    python coin.py /scans/<dossier_balayage> [--nom accel-icp-niv]

Plans du plafond et du grand mur : RANSAC sur le modèle redressé. Arête = leur intersection. Pour un nuage donné, chaque
point proche de l'arête (moins de 25 cm) reçoit d = distance à la plus proche des deux surfaces ; on regarde d en fonction
de la distance du point à l'arête : un angle vif garde d petit jusqu'à l'arête, un angle arrondi « coupe » le coin et d
monte près de l'arête. Mesure résumée : « rayon d'arrondi » = distance à l'arête sous laquelle d dépasse 1 cm.
"""
import glob, json, os, sys
import numpy as np
import open3d as o3d
import open3d.core as o3c


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp-niv")
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + nom + ".json")))]
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png"))); couleurs = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    modele = o3d.io.read_point_cloud(os.path.join(d, nom + ".ply")).voxel_down_sample(0.02)
    q = modele; plans = []
    for _ in range(6):
        (a, b, c, e), idx = q.segment_plane(0.02, 3, 1000)
        n = np.array([a, b, c]); s = np.linalg.norm(n); plans.append((n / s, e / s, len(idx))); q = q.select_by_index(idx, invert=True)
    hor = [p for p in plans if abs(p[0][1]) > 0.9]; ver = [p for p in plans if abs(p[0][2]) > 0.9]
    plafond = min(hor, key=lambda p: -p[1] / p[0][1])          # le plus haut (y le plus petit : y vers le bas)
    mur = max(ver, key=lambda p: p[2])
    n1, d1 = plafond[0], plafond[1]; n2, d2 = mur[0], mur[1]
    u = np.cross(n1, n2); u /= np.linalg.norm(u)
    A = np.stack([n1, n2, u]); P0 = np.linalg.solve(A, [-d1, -d2, 0])          # un point de l'arête
    print("angle entre plafond et mur : %.1f°" % np.degrees(np.arccos(abs(n1 @ n2))), flush=True)

    def profil(X, titre):
        r = X - P0; r_perp = r - np.outer(r @ u, u); dl = np.linalg.norm(r_perp, axis=1)
        m = dl < 0.25
        ds = np.minimum(np.abs(X[m] @ n1 + d1), np.abs(X[m] @ n2 + d2)); dl = dl[m]
        bins = np.arange(0, 0.26, 0.02); prof = []
        for a_, b_ in zip(bins[:-1], bins[1:]):
            s = (dl >= a_) & (dl < b_)
            prof.append(round(float(np.median(ds[s]) * 1000), 1) if s.sum() > 20 else None)
        rayon = next((bins[k + 1] for k in range(len(prof) - 1, -1, -1) if prof[k] is not None and prof[k] > 10), 0.0)
        print("%-34s rayon d'arrondi ≈ %4.0f mm | écart médian aux surfaces par tranche de 2 cm depuis l'arête : %s" % (titre, rayon * 1000, prof), flush=True)
        return {"titre": titre, "rayon_mm": round(float(rayon) * 1000), "profil_mm": prof}

    res = []
    # 1. images brutes seules : celles où l'arête est au milieu de l'image
    vv, uu = np.mgrid[0:480:2, 0:640:2]
    meilleurs = []
    for i in range(0, len(poses), 10):
        M = np.linalg.inv(poses[i]); pc = M[:3, :3] @ P0 + M[:3, 3]
        if pc[2] > 0.5 and abs(pc[1] / pc[2] * fy) < 120:
            meilleurs.append(i)
    for i in meilleurs[:3]:
        z = np.asarray(o3d.io.read_image(profs[i]))[vv, uu] / 1000.0; ok = (z > 0.5) & (z < 4)
        X = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1) @ poses[i][:3, :3].T + poses[i][:3, 3]
        res.append(profil(X, "image brute %d" % i))
    # 2. fusions avec différentes bandes de fusion
    app = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    intr = o3c.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64))
    for voxel, mult in ((0.006, 8.0), (0.006, 4.0), (0.006, 2.0), (0.004, 3.0)):
        vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.uint16, o3c.uint16), ((1), (1), (3)), voxel, 16, 50000, app)
        for i in range(0, len(poses), 2):
            prof = o3d.t.io.read_image(profs[i]).to(app); coul = o3d.t.io.read_image(couleurs[i]).to(app)
            ext = o3c.Tensor(np.linalg.inv(poses[i]))
            blocs = vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, 4.0, mult)
            vbg.integrate(blocs, prof, coul, intr, intr, ext, 1000.0, 4.0, mult)
        X = vbg.extract_point_cloud(3.0, 8000000).cpu().point.positions.numpy()
        res.append(profil(X, "fusion cubes %d mm, bande ×%.0f (%d mm)" % (voxel * 1000, mult, voxel * mult * 1000)))
    json.dump({"angle_deg": float(np.degrees(np.arccos(abs(n1 @ n2)))), "mesures": res}, open(os.path.join(d, "coin.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
