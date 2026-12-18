"""Corriger l'écart montée / descente du balayage au moteur.

Constat (resolution.py) : les images prises en montant et celles prises en descendant donnent deux cartes du mur qui
diffèrent de ~6 mm, contre ~1 mm entre images voisines. Cause probable : le jeu de la tête (l'auteur : « le seul mouvement
parasite qui reste est dans le moteur ») et le retard de l'accéléromètre, qui dépendent du sens.

Méthode, sans vérité terrain : on cherche la petite correction rigide C appliquée aux seules images « descente »
(rotation δ autour de l'axe du moteur, décalage dy, dz) qui rend les deux nuages « montée » et « descente » les plus
cohérents possible. Objectif = distance moyenne tronquée (à 3 cm) de chaque point « descente » au nuage « montée », sur
toute la scène. Validation : les images d'un sens sont coupées en deux moitiés (paires/impaires) ; on apprend C sur
une moitié et on mesure sur l'autre.

    python jeu.py /scans/<balayage> [--nom accel-icp]
Écrit jeu.json et, si la correction aide, trajectoire-<nom>-jeu.json (poses corrigées) pour refondre le modèle.
"""
import glob, json, os, sys
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp", str)
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + nom + ".json")))]
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png"))); n = min(len(poses), len(profs))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    bil = json.load(open(os.path.join(d, "balayage-reco.json")))
    P = np.array([0, bil["axe_y_m"], bil["axe_z_m"]])                 # axe du moteur, repère de la 1re image
    # sens de chaque image : d'après l'angle réellement suivi (poses), lissé
    th = np.array([Rot.from_matrix(p[:3, :3]).as_rotvec()[0] for p in poses[:n]])
    v = np.gradient(np.convolve(np.pad(th, 7, mode="edge"), np.ones(15) / 15, mode="valid"))
    seuil = np.percentile(np.abs(v), 30)
    monte, desc = np.flatnonzero(v > seuil), np.flatnonzero(v < -seuil)
    print("images montée %d, descente %d, à l'arrêt/indécises %d" % (len(monte), len(desc), n - len(monte) - len(desc)), flush=True)
    vv, uu = np.mgrid[4:480:6, 4:640:6]

    def pts(i):
        z = np.asarray(o3d.io.read_image(profs[i]))[vv, uu].astype(np.float64) / 1000.0
        ok = (z > 0.6) & (z < 3.8)
        X = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
        return X @ poses[i][:3, :3].T + poses[i][:3, 3]

    def nuage(ids):
        X = np.concatenate([pts(i) for i in ids])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(0.008)
        return np.asarray(pc.points)

    sel_m, sel_d = monte[::3], desc[::3]
    M_pair, M_imp = nuage(sel_m[0::2]), nuage(sel_m[1::2])
    D_pair, D_imp = nuage(sel_d[0::2]), nuage(sel_d[1::2])
    arbre = {"pair": cKDTree(M_pair), "imp": cKDTree(M_imp)}

    def C(x):
        dl, dy, dz = x
        R = Rot.from_rotvec([np.radians(dl), 0, 0]).as_matrix()
        T = np.identity(4); T[:3, :3] = R; T[:3, 3] = P - R @ P + np.array([0, dy, dz]); return T

    def cout(x, D, a):
        T = C(x); Y = D @ T[:3, :3].T + T[:3, 3]
        dd, _ = arbre[a].query(Y[::2], k=1, distance_upper_bound=0.03)
        return float(np.mean(np.minimum(dd, 0.03)))

    res = {}
    x0 = np.zeros(3)
    for app_, test in (("pair", "imp"), ("imp", "pair")):
        D_app = D_pair if app_ == "pair" else D_imp; D_test = D_imp if test == "imp" else D_pair
        r = minimize(lambda x: cout(x, D_app, app_), x0, method="Nelder-Mead",
                     options={"initial_simplex": [[0, 0, 0], [0.5, 0, 0], [0, 0.005, 0], [0, 0, 0.005]], "xatol": 0.01, "fatol": 1e-6, "maxfev": 120})
        avant, apres = cout(x0, D_test, test), cout(r.x, D_test, test)
        res["appris_sur_" + app_] = {"delta_deg": round(float(r.x[0]), 3), "dy_mm": round(float(r.x[1]) * 1000, 2), "dz_mm": round(float(r.x[2]) * 1000, 2),
                                     "ecart_test_avant_mm": round(avant * 1000, 3), "ecart_test_apres_mm": round(apres * 1000, 3)}
        print(app_, "→", test, res["appris_sur_" + app_], flush=True)
    # référence : deux moitiés d'un même sens (le plancher atteignable)
    dd, _ = arbre["pair"].query(M_imp[::2], k=1, distance_upper_bound=0.03)
    res["plancher_meme_sens_mm"] = round(float(np.mean(np.minimum(dd, 0.03))) * 1000, 3)
    print("plancher (montée contre montée) :", res["plancher_meme_sens_mm"], "mm", flush=True)
    xs = np.array([[res[k]["delta_deg"], res[k]["dy_mm"] / 1000, res[k]["dz_mm"] / 1000] for k in ("appris_sur_pair", "appris_sur_imp")])
    xm = xs.mean(0); res["correction_moyenne"] = {"delta_deg": round(float(xm[0]), 3), "dy_mm": round(float(xm[1]) * 1000, 2), "dz_mm": round(float(xm[2]) * 1000, 2)}
    gain = np.mean([res[k]["ecart_test_avant_mm"] - res[k]["ecart_test_apres_mm"] for k in ("appris_sur_pair", "appris_sur_imp")])
    res["gain_moyen_mm"] = round(float(gain), 3)
    if gain > 0.05:
        T = C(xm); dset = set(desc.tolist())
        nouv = [(T @ p if i in dset else p).tolist() for i, p in enumerate(poses[:n])]
        json.dump(nouv, open(os.path.join(d, "trajectoire-" + nom + "-jeu.json"), "w"))
        res["trajectoire_corrigee"] = "trajectoire-" + nom + "-jeu.json"
    json.dump(res, open(os.path.join(d, "jeu.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
