"""Balayage : nuage de points SANS la limite de 4 m de la reconstruction (voir jusqu'où la Kinect mesure, à travers une vitre).

    python loin.py /scans/<balayage> [--axe 0.176,0.077] [--sens -1] [--retard -0.04] [--max 10] [--pas 3] [--nom loin]

Pas de fusion volumique (elle coupe à 4 m) : chaque image est posée par l'angle de l'accéléromètre autour de l'axe du moteur
(réglages pris d'un balayage déjà calculé), puis tous les points sont empilés et
réduits en cubes de 2 cm. Couleur = distance au capteur (la couleur réelle est trop sombre la nuit), sauf --couleur.
Écrit <nom>.ply/.bin et les fichiers de l'éditeur (trajectoire-, etats-, images-, progression-<nom>.json), plus loin.json
(répartition des distances mesurées).
"""
import glob, json, os, struct, sys
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as Rot


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/")
    py, pz = [float(x) for x in arg("--axe", "0.176,0.077", str).split(",")]
    sens, retard, zmax, pas, nom = arg("--sens", -1.0), arg("--retard", -0.04), arg("--max", 10.0), arg("--pas", 3, int), arg("--nom", "loin", str)
    couleurs = sorted(glob.glob(os.path.join(d, "color", "*.jpg"))); profs = sorted(glob.glob(os.path.join(d, "depth", "*.png")))
    n = min(len(couleurs), len(profs))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    t_acc = a[:, 1] - a[:, 5] / 1000.0
    g = np.stack([-a[:, 2], -a[:, 3], a[:, 4]], 1); g /= np.linalg.norm(g, axis=1, keepdims=True)
    tang = np.unwrap(np.arctan2(g[:, 2], g[:, 1]))
    th = np.interp(a[:, 1] + retard, t_acc, tang)
    th = np.convolve(np.pad(th, 3, mode="edge"), np.ones(7) / 7, mode="valid"); th = (th - th[0]) * sens

    def pose(t):
        R = Rot.from_rotvec([t, 0, 0]).as_matrix(); P = np.array([0, py, pz])
        M = np.identity(4); M[:3, :3] = R; M[:3, 3] = P - R @ P
        return M

    vv, uu = np.mgrid[1:480:2, 1:640:2]
    tout, toutes_z, cols = [], [], []
    for i in range(0, n, pas):
        z = np.asarray(o3d.io.read_image(profs[i]))[vv, uu].astype(np.float64) / 1000.0
        ok = (z > 0.5) & (z < zmax)
        X = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
        M = pose(th[i]); tout.append(X @ M[:3, :3].T + M[:3, 3]); toutes_z.append(z[ok])
        if "--couleur" in sys.argv:
            c = np.asarray(o3d.io.read_image(couleurs[i]))[vv, uu][ok] / 255.0; cols.append(c)
    P = np.concatenate(tout); Z = np.concatenate(toutes_z)
    if cols:
        C = np.concatenate(cols)
        if "--eclaircir" in sys.argv:   # images de nuit très sombres : luminosité étirée jusqu'à son 90e centile (les LED vives
            L = C.mean(1)                #  saturent, tant pis), puis gamma 0,45
            C = np.clip(C / max(np.percentile(L, 90), 1e-3), 0, 1) ** 0.45
    else:   # distance : bleu (près) → vert → jaune → rouge (loin), échelle 0,5-8 m
        t = np.clip((Z - 0.5) / 7.5, 0, 1)
        C = np.stack([np.clip(2 * t, 0, 1), 1 - np.abs(2 * t - 1), np.clip(1 - 2 * t, 0, 1)], 1)
    nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); nu.colors = o3d.utility.Vector3dVector(C)
    nu = nu.voxel_down_sample(0.02)
    o3d.io.write_point_cloud(os.path.join(d, nom + ".ply"), nu)
    xyz, rvb = np.asarray(nu.points) * np.array([1, -1, 1]), np.asarray(nu.colors)
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(d, nom + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    json.dump([pose(th[i]).tolist() for i in range(n)], open(os.path.join(d, "trajectoire-" + nom + ".json"), "w"))
    json.dump([1] * n, open(os.path.join(d, "etats-" + nom + ".json"), "w"))
    json.dump([[os.path.basename(d), int(os.path.basename(c)[:6])] for c in couleurs[:n]], open(os.path.join(d, "images-" + nom + ".json"), "w"))
    json.dump({"etat": "terminé", "voxel_m": 0.02, "corrections": 0}, open(os.path.join(d, "progression-" + nom + ".json"), "w"))
    bornes = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    h = np.histogram(Z, bornes)[0]
    bilan = {"points_mesures": int(len(Z)), "repartition_pct": {f"{bornes[k]}-{bornes[k+1]} m": round(100 * h[k] / len(Z), 2) for k in range(len(h))},
             "plus_loin_m_p99_9": round(float(np.percentile(Z, 99.9)), 2), "plus_loin_m_max": round(float(Z.max()), 2), "points_nuage": len(nu.points)}
    json.dump(bilan, open(os.path.join(d, "loin.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(bilan, ensure_ascii=False))


if __name__ == "__main__":
    main()
