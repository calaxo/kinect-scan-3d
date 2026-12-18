"""Expérience (idée de l'auteur) : une correction faite à la main dans l'éditeur est un triplet
entrée (le modèle pas terrible) → geste (le déplacement d'un passage) → verdict (« c'est super propre »).
Peut-on retrouver ce geste automatiquement, et comment la netteté du modèle réagit-elle quand on se trompe ?

    python sensibilite.py /scans/<dossier> --base plan2 --corrections corrections-appliquees-exemple.json --k 1

1. Nuage des passages déplacés (la correction n° k) et nuage des autres passages dans la même zone, posés avec la
   trajectoire de base (avant correction).
2. Netteté = « variance de plan moyenne » (MPV, Razlaw et al. 2015) : pour des points tirés au hasard dans la zone, plus
   petite valeur propre de la covariance de leurs 30 voisins, moyennée. Un mur dédoublé est épais : la MPV monte.
   (Kornilova et Ferrer 2021 montrent qu'elle suit l'erreur de trajectoire sans vérité terrain.)
3. Courbes : MPV sans correction, avec celle de l'auteur, puis en décalant sa correction le long de chaque axe (x, y, z :
   ±40 cm) et autour de chaque axe (±12°).
4. Recherche automatique (métaheuristique) : partant de « pas de correction », un recuit simulé puis une descente
   de Nelder-Mead cherchent le déplacement (6 paramètres) qui minimise la MPV. On compare au geste de l'auteur.
Écrit sensibilite-<k>.json et sensibilite-<k>.png dans le dossier du scan.
"""
import json, os, sys, time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/")
    base, fcorr, k = arg("--base", "plan2"), arg("--corrections", "corrections-appliquees-exemple.json"), arg("--k", 1, int)
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + base + ".json")))]
    etats = json.load(open(os.path.join(d, "etats-" + base + ".json")))
    origine = json.load(open(os.path.join(d, "images-" + base + ".json")))
    op = json.load(open(os.path.join(d, fcorr), encoding="utf-8"))[k - 1]
    G = np.array(op["G"]) if "G" in op else (np.diag([1, -1, 1, 1]) @ np.array(op["G_page"]).reshape(4, 4) @ np.diag([1, -1, 1, 1]))
    ints = op["intervalles"]
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    racine = os.path.dirname(d)
    vv, uu = np.mgrid[2:480:4, 2:640:4]
    n = min(len(poses), len(etats), len(origine))
    dedans = np.zeros(n, bool)
    for a, b in ints:
        dedans[a:b + 1] = True
    t0 = time.time()

    def pts(i):
        p = o3d.io.read_image(os.path.join(racine, origine[i][0], "depth", "%06d.png" % origine[i][1]))
        z = np.asarray(p)[vv, uu].astype(np.float64) / 1000.0
        ok = (z > 0.5) & (z < 3.0)
        c = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
        return c @ poses[i][:3, :3].T + poses[i][:3, 3]

    A = np.concatenate([pts(i) for i in range(n) if dedans[i] and etats[i] > 0 and i % 3 == 0])     # passages déplacés
    A = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A)).voxel_down_sample(0.012).points)
    # zone : là où les passages déplacés tombent, avec ou sans la correction de l'auteur, élargie de 40 cm
    Ac = A @ G[:3, :3].T + G[:3, 3]
    lo, hi = np.minimum(A.min(0), Ac.min(0)) - 0.4, np.maximum(A.max(0), Ac.max(0)) + 0.4
    B = []
    for i in range(0, n, 4):
        if dedans[i] or etats[i] == 0:
            continue
        q = pts(i); m = ((q >= lo) & (q <= hi)).all(1)
        if m.sum() > 50:
            B.append(q[m])
    B = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(B))).voxel_down_sample(0.012).points)
    centre = A.mean(0)
    print("passages déplacés : %d points ; autres passages dans la zone : %d points ; %.0f s" % (len(A), len(B), time.time() - t0), flush=True)
    rng = np.random.default_rng(0)
    arbreB = cKDTree(B)

    def mpv(Gx):
        """netteté de la zone avec les passages déplacés par Gx : variance de plan moyenne (cm²), plus bas = plus net"""
        Am = A @ Gx[:3, :3].T + Gx[:3, 3]
        tous = np.concatenate([Am, B]); arbre = cKDTree(tous)
        # points de requête : ceux des passages déplacés qui ont des voisins des autres passages (zone commune)
        dB, _ = arbreB.query(Am, k=1, distance_upper_bound=0.15)
        commun = np.isfinite(dB)
        if commun.sum() < 200:
            return 99.0, float(commun.mean())
        idx = rng.choice(np.nonzero(commun)[0], min(4000, commun.sum()), replace=False) if False else np.nonzero(commun)[0][::max(1, commun.sum() // 4000)]
        _, nb = arbre.query(Am[idx], k=30)
        P = tous[nb] - tous[nb].mean(1, keepdims=True)
        C = np.einsum("nki,nkj->nij", P, P) / 30
        lam = np.linalg.eigvalsh(C)[:, 0]
        return float(np.mean(lam) * 1e4), float(commun.mean())

    def G_de(x):
        """x = (tx, ty, tz en m, rx, ry, rz en degrés), rotation autour du centre des passages déplacés"""
        R = Rot.from_rotvec(np.radians(x[3:])).as_matrix()
        M = np.identity(4); M[:3, :3] = R; M[:3, 3] = centre - R @ centre + x[:3]
        return M

    # Objectif « cohérence » (version 2, après le premier résultat : la MPV se laissait tromper en poussant les points
    # dans le vide) : part des points déplacés qui tombent à moins de 2 cm d'une surface des autres passages (distance au plan
    # tangent de leur plus proche voisin, normales estimées). Fuir dans le vide donne 0 : impossible de tricher.
    if arg("--objectif", "mpv") == "coherence":
        nB = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(B)); nB.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.06, 30))
        NB = np.asarray(nB.normals)
        As = A[rng.choice(len(A), min(40000, len(A)), replace=False)]

        def mpv(Gx):                     # même nom pour réutiliser la suite : ici, plus bas = plus cohérent (1 − part cohérente)
            Am = As @ Gx[:3, :3].T + Gx[:3, 3]
            dist, j = arbreB.query(Am, k=1, distance_upper_bound=0.10)
            ok = np.isfinite(dist)
            if not ok.any():
                return 1.0, 0.0
            dplan = np.abs(((Am[ok] - B[j[ok]]) * NB[j[ok]]).sum(1))
            bon = (dplan < 0.02).sum() / len(Am)
            return float(1 - bon), float(ok.mean())
    I = np.identity(4)
    base_mpv, base_rec = mpv(I)
    auteur_mpv, auteur_rec = mpv(G)
    print("MPV sans correction : %.3f cm² (recouvrement %.0f %%) ; avec la correction de l'auteur : %.3f cm² (%.0f %%)" % (base_mpv, base_rec * 100, auteur_mpv, auteur_rec * 100), flush=True)

    # courbes de sensibilité autour du geste de l'auteur
    courbes = {}
    for j, nom in enumerate(["x", "y", "z", "rx", "ry", "rz"]):
        pas = np.linspace(-0.4, 0.4, 17) if j < 3 else np.linspace(-12, 12, 17)
        vals = []
        for s in pas:
            x = np.zeros(6); x[j] = s
            vals.append(mpv(G_de(x) @ G)[0])
        courbes[nom] = [[round(float(s), 3), round(v, 4)] for s, v in zip(pas, vals)]
        print("  axe %s : minimum à %+.2f %s (MPV %.3f)" % (nom, pas[int(np.argmin(vals))], "m" if j < 3 else "°", min(vals)), flush=True)

    # recherche automatique depuis « pas de correction » : recuit simulé grossier, puis Nelder-Mead
    def cout(x):
        return mpv(G_de(x))[0]
    x, f = np.zeros(6), base_mpv
    meilleur = (f, x.copy()); T = 0.5
    echelle = np.array([0.25, 0.25, 0.25, 6, 6, 6])
    for it in range(250):
        y = x + rng.normal(0, 1, 6) * echelle * (0.3 + 0.7 * (1 - it / 250))
        fy = cout(y)
        if fy < f or rng.random() < np.exp(-(fy - f) / max(T, 1e-6)):
            x, f = y, fy
            if f < meilleur[0]:
                meilleur = (f, x.copy())
        T *= 0.985
    res = minimize(cout, meilleur[1], method="Nelder-Mead", options={"maxfev": 250, "xatol": 0.003, "fatol": 1e-4})
    xa = res.x
    Ga = G_de(xa)
    # écart entre le geste trouvé et celui de l'auteur, mesuré sur les points déplacés
    ecart = np.linalg.norm((A @ Ga[:3, :3].T + Ga[:3, 3]) - (A @ G[:3, :3].T + G[:3, 3]), axis=1)
    print("recherche automatique : MPV %.3f cm² ; déplacement trouvé %.0f cm, %.1f° ; écart moyen au geste de l'auteur %.0f cm" %
          (res.fun, np.linalg.norm(xa[:3]) * 100, np.linalg.norm(xa[3:]), ecart.mean() * 100), flush=True)
    auteur_x = (G[:3, 3] - (centre - G[:3, :3] @ centre))
    bilan = {"correction": k, "detail": op.get("detail"), "intervalles": ints, "points_deplaces": len(A), "points_autres": len(B),
             "mpv_sans_correction_cm2": round(base_mpv, 4), "mpv_correction_auteur_cm2": round(auteur_mpv, 4), "mpv_recherche_auto_cm2": round(float(res.fun), 4),
             "geste_auteur_translation_m": [round(float(v), 3) for v in auteur_x], "geste_auto": [round(float(v), 3) for v in xa],
             "ecart_auto_auteur_cm": round(float(ecart.mean() * 100), 1), "courbes": courbes, "duree_s": round(time.time() - t0, 1)}
    bilan["objectif"] = arg("--objectif", "mpv")
    json.dump(bilan, open(os.path.join(d, "sensibilite-%d-%s.json" % (k, bilan["objectif"])), "w"), ensure_ascii=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for nom in ("x", "y", "z"):
            ax[0].plot(*zip(*courbes[nom]), label=nom)
        for nom in ("rx", "ry", "rz"):
            ax[1].plot(*zip(*courbes[nom]), label=nom)
        for a_, t in zip(ax, ("décalage autour du geste de l'auteur (m)", "rotation autour du geste de l'auteur (°)")):
            a_.axhline(base_mpv, color="red", ls="--", label="sans correction"); a_.axvline(0, color="gray", lw=0.5)
            a_.set_xlabel(t); a_.set_ylabel("MPV (cm², plus bas = plus net)"); a_.legend()
        plt.tight_layout(); plt.savefig(os.path.join(d, "sensibilite-%d.png" % k), dpi=90)
    except Exception as e:
        print("pas de graphique :", e)
    print("fini en %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
