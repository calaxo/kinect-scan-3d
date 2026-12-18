"""Orientation de l'écran du portable vu par la Kinect (question de l'auteur : « il est posé un peu n'importe comment,
est-ce que ça joue sur tes résultats ? »).

Deux mesures indépendantes, image par image, sur l'enregistrement du damier :
- couleur : position du damier (solvePnP, focale 540 px, case --case) → normale de l'écran ;
- profondeur : plan ajusté aux points 3D de la Kinect sur l'écran → normale.
Puis, avec l'accéléromètre (gravité), l'inclinaison de l'écran par rapport à la verticale et son orientation gauche/droite.
Effet sur les résultats : angle de vue (un écran LCD change de luminosité et de couleur selon l'angle), et raccourci
de perspective du damier.

    python angle_ecran.py /scans/<dossier_damier> [--case 0.0321] [--motif 5x4] [--f 540]
"""
import glob, json, os, sys
import numpy as np
import cv2


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); case = arg("--case", 0.0321); f = arg("--f", 540.0)
    motif = tuple(int(x) for x in arg("--motif", "5x4", str).split("x"))
    K = np.array([[f, 0, 319.5], [0, f, 239.5], [0, 0, 1]])
    obj = np.zeros((motif[0] * motif[1], 3), np.float32); obj[:, :2] = np.mgrid[0:motif[0], 0:motif[1]].T.reshape(-1, 2) * case
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    couls = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    lignes = []
    for i in range(0, len(couls), 15):
        g = cv2.imread(couls[i], 0)
        ok, c = cv2.findChessboardCornersSB(g, motif, flags=cv2.CALIB_CB_EXHAUSTIVE)
        if not ok: continue
        _, rv, tv = cv2.solvePnP(obj, c, K, None)
        R, _ = cv2.Rodrigues(rv); n_c = R[:, 2]; t = tv.ravel()
        if n_c @ t > 0: n_c = -n_c                                       # normale vers la caméra
        # profondeur : plan sur les pixels du damier
        z = cv2.imread(os.path.join(d, "depth", "%06d.png" % i), cv2.IMREAD_UNCHANGED).astype(float) / 1000
        m = np.zeros(z.shape, np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(c.reshape(-1, 2).astype(np.int32)), 1)
        v, u = np.nonzero(m & (z > 0.3))
        X = np.stack([(u - 319.5) * z[v, u] / f, (v - 239.5) * z[v, u] / f, z[v, u]], 1)
        cen = X.mean(0); _, _, vt = np.linalg.svd(X - cen, full_matrices=False); n_z = vt[2]
        if n_z @ cen > 0: n_z = -n_z
        gvec = np.array([-a[i, 2], -a[i, 3], a[i, 4]]); gvec /= np.linalg.norm(gvec)   # vers le bas, repère caméra
        def angles(n):
            vue = np.degrees(np.arccos(abs(n @ (-t / np.linalg.norm(t)))))         # angle entre la normale et le regard
            incl = 90 - np.degrees(np.arccos(abs(n @ gvec)))                        # 0 = écran vertical
            h = n - (n @ gvec) * gvec; h /= np.linalg.norm(h)
            vise = -t - (-t @ gvec) * gvec; vise /= np.linalg.norm(vise)
            lacet = np.degrees(np.arctan2(np.cross(vise, h) @ gvec, vise @ h))      # tourné à gauche/droite
            return vue, incl, lacet
        lignes.append([i, float(np.linalg.norm(t))] + list(angles(n_c)) + list(angles(n_z)) +
                      [float(np.degrees(np.arccos(abs(n_c @ n_z))))])
    L = np.array(lignes)
    med = np.median(L, 0)
    res = {"images": len(L), "distance_m": round(med[1], 3),
           "damier_couleur": {"angle_de_vue_deg": round(med[2], 1), "inclinaison_vs_verticale_deg": round(med[3], 1), "rotation_gauche_droite_deg": round(med[4], 1)},
           "plan_profondeur": {"angle_de_vue_deg": round(med[5], 1), "inclinaison_vs_verticale_deg": round(med[6], 1), "rotation_gauche_droite_deg": round(med[7], 1)},
           "ecart_entre_les_deux_normales_deg": round(med[8], 1),
           "dispersion_deg": {"couleur": round(float(np.std(L[:, 2])), 2), "profondeur": round(float(np.std(L[:, 5])), 2)}}
    res["raccourci_perspective_pct"] = round(100 * (1 - np.cos(np.radians(med[2]))), 1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(os.path.join(d, "angle_ecran.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
