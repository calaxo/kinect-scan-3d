"""Étalonnage de la Kinect avec le damier imprimé (9 × 6 coins intérieurs, cases de 25 mm, sur un carton plat).

    python calib_kinect.py /scans/<dossier> [--case 0.025] [--motif 9x6] [--simple]
    --simple : peu de couverture du champ (damier fixe, seule l'inclinaison change) : centre optique fixé au milieu,
    fx = fy, une seule distorsion radiale k1 ; sinon le calcul est mal posé.

1. Couleur : coins du damier cherchés dans les images (OpenCV, méthode « SB », précise) ; on garde les images nettes
   (le damier n'a presque pas bougé depuis l'image d'avant) et variées (positions et inclinaisons différentes), jusqu'à 45.
   calibrateCamera donne fx, fy, cx, cy et la distorsion de l'objectif, avec l'erreur de reprojection.
2. Profondeur : pour chaque image gardée, la position exacte du damier (solvePnP) donne le plan du carton. La profondeur
   mesurée par la Kinect sur le carton est comparée à celle que ce plan prévoit, pixel par pixel :
   erreur d'échelle et de décalage (z_vrai ≈ a · z_mesuré + b), puis carte de l'erreur restante selon la position dans
   l'image (cases de 40 × 40 pixels) : la déformation propre du capteur.
Écrit calibration.json dans le dossier du scan (et l'affiche), à recopier dans reconstruction/ une fois validé.
"""
import glob, json, os, sys
import cv2
import numpy as np


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); case = arg("--case", 0.025); motif = tuple(int(x) for x in arg("--motif", "9x6", str).split("x")); simple = "--simple" in sys.argv
    couleurs = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    obj = np.zeros((motif[0] * motif[1], 3), np.float32); obj[:, :2] = np.mgrid[0:motif[0], 0:motif[1]].T.reshape(-1, 2) * case
    trouves, avant = [], None
    for k, f in enumerate(couleurs[::2]):
        g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(3.0, (8, 8)).apply(g)                   # lumière violette et sombre : on remonte le contraste
        ok, c = cv2.findChessboardCornersSB(g, motif, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            bouge = np.inf if avant is None else float(np.abs(c - avant).max())
            trouves.append((f, c, bouge)); avant = c
        else:
            avant = None
    nets = [t for t in trouves if t[2] < 1.5]                       # le damier a bougé de moins de 1,5 pixel en 2 images
    print("damier trouvé dans", len(trouves), "images sur", len(couleurs) // 2, "; nettes :", len(nets), flush=True)
    # variété : une image par « case » de position du centre et de taille apparente du damier
    vus, garde = set(), []
    for f, c, _ in nets:
        cen = c.reshape(-1, 2).mean(0); taille = np.ptp(c.reshape(-1, 2)[:, 0])
        cle = (int(cen[0] // 40), int(cen[1] // 24), int(taille // 30))
        if cle not in vus:
            vus.add(cle); garde.append((f, c))
    garde = garde[:45]
    print("images gardées (variées) :", len(garde), flush=True)
    if len(garde) < 8:
        raise SystemExit("trop peu d'images variées : bouger le damier dans tout le champ, à plusieurs distances et inclinaisons")
    K0 = np.array([[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]])
    fl = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
          cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | (cv2.CALIB_FIX_K1 if "--sans-distorsion" in sys.argv else 0)) if simple else 0
    rms, Kc, dist, rv, tv = cv2.calibrateCamera([obj] * len(garde), [c for _, c in garde], (640, 480), K0.copy() if simple else None, None, flags=fl)
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    print("distance du damier (m) : %.2f à %.2f" % (min(np.linalg.norm(t) for t in tv), max(np.linalg.norm(t) for t in tv)), flush=True)
    print("couleur : fx %.1f fy %.1f cx %.1f cy %.1f | distorsion %s | erreur de reprojection %.3f px" % (fx, fy, cx, cy, np.round(dist.ravel(), 4).tolist(), rms), flush=True)

    # profondeur contre plan du damier
    zm, zv, uu_all, vv_all = [], [], [], []
    for (f, c), r, t in zip(garde, rv, tv):
        num = int(os.path.basename(f)[:6])
        p = cv2.imread(os.path.join(d, "depth", "%06d.png" % num), cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000.0
        R, _ = cv2.Rodrigues(r); n = R[:, 2]; P0 = t.ravel()           # plan du damier : normale = axe z du damier
        # pixels à l'intérieur du damier (enveloppe des coins, un peu rétrécie)
        coins = c.reshape(-1, 2).astype(np.float32); hull = cv2.convexHull(coins)
        m = np.zeros((480, 640), np.uint8); cv2.fillConvexPoly(m, hull.astype(np.int32), 1)
        m = cv2.erode(m, np.ones((7, 7), np.uint8))
        v, u = np.nonzero(m & (p > 0.3))
        if len(u) < 200:
            continue
        pts = cv2.undistortPoints(np.stack([u, v], 1).astype(np.float32).reshape(-1, 1, 2), Kc, dist).reshape(-1, 2)
        ray = np.concatenate([pts, np.ones((len(pts), 1))], 1)          # direction du rayon (z = 1)
        z_plan = (n @ P0) / (ray @ n)                                   # profondeur (z) où le rayon coupe le plan
        zm.append(p[v, u]); zv.append(z_plan); uu_all.append(u); vv_all.append(v)
    zm, zv, U, V = map(np.concatenate, (zm, zv, uu_all, vv_all))
    A = np.stack([zm, np.ones_like(zm)], 1); (a, b), *_ = np.linalg.lstsq(A, zv, rcond=None)
    e0 = zv - zm; e1 = zv - (a * zm + b)
    print("profondeur : %d mesures ; écart brut médian %.1f mm (écart-type %.1f) ; correction z_vrai = %.4f · z + %.1f mm → écart-type %.1f mm" %
          (len(zm), np.median(e0) * 1000, e0.std() * 1000, a, b * 1000, e1.std() * 1000), flush=True)
    carte = np.full((12, 16), np.nan); compte = np.zeros((12, 16), int)
    for i in range(12):
        for j in range(16):
            s = (V // 40 == i) & (U // 40 == j)
            if s.sum() > 30:
                carte[i, j] = np.median(e1[s]) * 1000; compte[i, j] = s.sum()
    ok = ~np.isnan(carte)
    print("déformation résiduelle selon la position dans l'image (mm, cases de 40 px) : de %.1f à %.1f, couverture %d/192 cases" %
          (np.nanmin(carte), np.nanmax(carte), ok.sum()), flush=True)
    res = {"images_damier": len(trouves), "images_gardees": len(garde), "couleur": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "distorsion": dist.ravel().tolist(), "reprojection_px": rms},
           "par_defaut": {"fx": 525.0, "fy": 525.0, "cx": 319.5, "cy": 239.5},
           "profondeur": {"mesures": int(len(zm)), "ecart_brut_median_mm": float(np.median(e0) * 1000), "echelle_a": float(a), "decalage_b_mm": float(b * 1000),
                          "ecart_type_avant_mm": float(e0.std() * 1000), "ecart_type_apres_mm": float(e1.std() * 1000),
                          "carte_mm_40px": [[None if np.isnan(x) else round(float(x), 1) for x in ligne] for ligne in carte]}}
    json.dump(res, open(os.path.join(d, "calibration.json"), "w"), ensure_ascii=False, indent=1)
    print("écrit", os.path.join(d, "calibration.json"))


if __name__ == "__main__":
    main()
