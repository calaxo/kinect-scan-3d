"""Étalonnage de la focale de la Kinect par le balayage au moteur (remarque de l'auteur : les murs plats sortent courbés
en éventail, avec l'angle de la caméra). Hypothèse : la focale par défaut (525) est fausse ; une mauvaise focale fait voir
un plan légèrement penché selon l'endroit de l'image, et en recollant des vues prises à des inclinaisons différentes les
murs se courbent.

    python calib_focale.py /scans/<dossier_balayage>

Le mouvement est connu (rotation pure autour de l'axe du moteur, angle par l'accéléromètre) : on cherche ensemble le facteur
de focale f (fx = fy = 525 f, centre optique inchangé), l'axe du moteur et le retard de l'accéléromètre qui rendent les
40 images témoins les plus cohérentes (part des points à moins de 1,5 cm des autres images). Contrôle indépendant :
planéité du grand mur (écart quadratique des points au meilleur plan), mesurée sur le nuage fusionné avec chaque focale.
Écrit calib-focale.json.
"""
import glob, json, os, sys, time
import numpy as np
import open3d as o3d
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot


def main():
    d = sys.argv[1].rstrip("/")
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png"))); n = len(profs)
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx0, cx, cy = K[0], K[6], K[7]
    b = json.load(open(os.path.join(d, "balayage-reco.json")))
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    t_acc = a[:, 1] - a[:, 5] / 1000.0
    g = np.stack([-a[:, 2], -a[:, 3], a[:, 4]], 1); g /= np.linalg.norm(g, axis=1, keepdims=True)
    tang = np.unwrap(np.arctan2(g[:, 2], g[:, 1])); t_img = a[:, 1]; sens = b["sens"]

    def angles(retard):
        th = np.interp(t_img + retard, t_acc, tang)
        th = np.convolve(np.pad(th, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        return (th - th[0]) * sens

    choix = np.linspace(0, n - 1, 40).astype(int)
    vv, uu = np.mgrid[4:480:6, 4:640:6]
    Z = {i: np.asarray(o3d.io.read_image(profs[i]))[vv, uu].astype(np.float64) / 1000.0 for i in choix}

    def nuage(i, f):
        z = Z[i]; ok = (z > 0.5) & (z < 4.0)
        return np.stack([(uu[ok] - cx) * z[ok] / (fx0 * f), (vv[ok] - cy) * z[ok] / (fx0 * f), z[ok]], 1)

    def pose(theta, py, pz):
        R = Rot.from_rotvec([theta, 0, 0]).as_matrix(); P = np.array([0, py, pz])
        M = np.identity(4); M[:3, :3] = R; M[:3, 3] = P - R @ P
        return M

    def monde(f, py, pz, retard, ids=choix):
        th = angles(retard)
        return [nuage(i, f) @ pose(th[i], py, pz)[:3, :3].T + pose(th[i], py, pz)[:3, 3] for i in ids]

    def coherence(x):
        f, py, pz, retard = x
        W = monde(f, py, pz, retard)
        bon = tot = 0
        for k in range(0, len(choix), 3):
            autres = np.concatenate([W[j] for j in range(len(choix)) if abs(j - k) > 2])
            dd, _ = cKDTree(autres).query(W[k], k=1); bon += (dd < 0.015).sum(); tot += len(dd)
        return bon / tot

    def planeite(f, py, pz, retard):
        """écart quadratique (mm) au meilleur plan des points du grand mur (plan le plus peuplé, RANSAC) sur toutes les images témoins"""
        P = np.concatenate(monde(f, py, pz, retard))
        nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.01)
        (A, B, C, D), idx = nu.segment_plane(0.05, 3, 2000)
        Q = np.asarray(nu.points)[idx]; nrm = np.array([A, B, C]) / np.linalg.norm([A, B, C])
        r = Q @ nrm + D / np.linalg.norm([A, B, C])
        return float(np.sqrt(np.mean(r ** 2)) * 1000), len(idx)

    t0 = time.time()
    py0, pz0, ret0 = b["axe_y_m"], b["axe_z_m"], b["retard_ms"] / 1000.0
    lignes = []
    for f in np.arange(0.90, 1.201, 0.025):
        c = coherence([f, py0, pz0, ret0]); pl, npl = planeite(f, py0, pz0, ret0)
        lignes.append([round(float(f), 3), round(float(f * fx0), 1), round(c, 4), round(pl, 1)])
        print("focale %.3f × 525 = %.0f px : cohérence %.4f, mur à %.1f mm de son plan" % (f, f * fx0, c, pl), flush=True)
    f_meilleur = max(lignes, key=lambda l: l[2])[0]
    r = minimize(lambda x: -coherence(x), [f_meilleur, py0, pz0, ret0], method="Nelder-Mead",
                 options={"maxfev": 100, "xatol": 0.001, "fatol": 1e-5, "initial_simplex": [[f_meilleur, py0, pz0, ret0], [f_meilleur + 0.02, py0, pz0, ret0], [f_meilleur, py0 + 0.02, pz0, ret0], [f_meilleur, py0, pz0 + 0.02, ret0], [f_meilleur, py0, pz0, ret0 + 0.03]]})
    f, py, pz, ret = r.x
    pl, _ = planeite(f, py, pz, ret); pl0, _ = planeite(1.0, py0, pz0, ret0)
    bilan = {"balayage_focale": lignes, "focale_facteur": round(float(f), 4), "focale_px": round(float(f * fx0), 1), "axe_y_m": round(float(py), 4), "axe_z_m": round(float(pz), 4),
             "retard_ms": round(float(ret) * 1000), "coherence": round(-float(r.fun), 4), "coherence_focale_525": round(coherence([1.0, py0, pz0, ret0]), 4),
             "mur_mm_focale_trouvee": round(pl, 1), "mur_mm_focale_525": round(pl0, 1), "duree_s": round(time.time() - t0, 1)}
    json.dump(bilan, open(os.path.join(d, "calib-focale.json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
