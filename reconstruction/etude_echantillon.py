"""Étude (idée de l'auteur) : faut-il toute l'image pour bien régler un scan ? On refait le réglage du balayage (position
de l'axe du moteur, retard de l'accéléromètre) en ne gardant qu'une partie des points de profondeur, et on compare au
réglage fait avec beaucoup de points : écart sur les paramètres, cohérence obtenue, temps de calcul.

    python etude_echantillon.py /scans/<dossier_balayage>

Configurations : un point tous les 4, 8, 16, 32, 64 pixels sur toute l'image, puis un point sur 8 dans le centre seul
(moitié, quart de l'image) et dans le bord seul. Chaque réglage : même grille grossière puis Nelder-Mead.
La référence est le réglage au pas de 4 pixels. Les cohérences sont toutes ré-évaluées avec le même juge (pas de 4) pour
être comparables. Écrit etude-echantillon.json.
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
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    t_acc = a[:, 1] - a[:, 5] / 1000.0
    g = np.stack([-a[:, 2], -a[:, 3], a[:, 4]], 1); g /= np.linalg.norm(g, axis=1, keepdims=True)
    tang = np.unwrap(np.arctan2(g[:, 2], g[:, 1])); t_img = a[:, 1]

    def angles(retard, sens):
        th = np.interp(t_img + retard, t_acc, tang)
        th = np.convolve(np.pad(th, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        return (th - th[0]) * sens

    choix = np.linspace(0, n - 1, 40).astype(int)
    profondeurs = {i: np.asarray(o3d.io.read_image(profs[i])).astype(np.float64) / 1000.0 for i in choix}

    def nuages(pas, zone):
        vv, uu = np.mgrid[pas // 2:480:pas, pas // 2:640:pas]
        if zone == "centre-moitie":
            m = (np.abs(uu - 320) < 160) & (np.abs(vv - 240) < 120)
        elif zone == "centre-quart":
            m = (np.abs(uu - 320) < 80) & (np.abs(vv - 240) < 60)
        elif zone == "bord":
            m = ~((np.abs(uu - 320) < 160) & (np.abs(vv - 240) < 120))
        else:
            m = np.ones(uu.shape, bool)
        out = {}
        for i in choix:
            z = profondeurs[i][vv, uu]; ok = m & (z > 0.5) & (z < 4.0)
            out[i] = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
        return out

    def pose(theta, py, pz):
        R = Rot.from_rotvec([theta, 0, 0]).as_matrix(); P = np.array([0, py, pz])
        M = np.identity(4); M[:3, :3] = R; M[:3, 3] = P - R @ P
        return M

    def coherence(x, P_img):
        py, pz, sens, retard = x
        th = angles(retard, sens)
        W = [P_img[i] @ pose(th[i], py, pz)[:3, :3].T + pose(th[i], py, pz)[:3, 3] for i in choix]
        bon = tot = 0
        for k in range(0, len(choix), 3):
            autres = np.concatenate([W[j] for j in range(len(choix)) if abs(j - k) > 2])
            if len(autres) == 0 or len(W[k]) == 0:
                continue
            dd, _ = cKDTree(autres).query(W[k], k=1)
            bon += (dd < 0.015).sum(); tot += len(dd)
        return bon / max(tot, 1)

    def regler(P_img):
        t0 = time.time(); best = (-1, None)
        for sens in (1, -1):
            for py in (-0.10, -0.05, 0.0, 0.05, 0.10):
                for pz in (-0.10, -0.05, 0.0, 0.05):
                    c = coherence([py, pz, sens, 0.0], P_img)
                    if c > best[0]:
                        best = (c, [py, pz, sens, 0.0])
        s = best[1][2]; x0 = best[1]
        r = minimize(lambda x: -coherence([x[0], x[1], s, x[2]], P_img), [x0[0], x0[1], 0.0], method="Nelder-Mead",
                     options={"maxfev": 80, "xatol": 0.002, "fatol": 1e-4, "initial_simplex": [[x0[0], x0[1], 0], [x0[0] + 0.03, x0[1], 0], [x0[0], x0[1] + 0.03, 0], [x0[0], x0[1], 0.05]]})
        return [float(r.x[0]), float(r.x[1]), s, float(r.x[2])], time.time() - t0, sum(len(v) for v in P_img.values())

    juge = nuages(4, "tout")
    configs = [(4, "tout"), (8, "tout"), (16, "tout"), (32, "tout"), (64, "tout"), (8, "centre-moitie"), (8, "centre-quart"), (8, "bord")]
    res = []
    for pas, zone in configs:
        P_img = juge if (pas, zone) == (4, "tout") else nuages(pas, zone)
        x, duree, npts = regler(P_img)
        res.append({"pas_px": pas, "zone": zone, "points": npts, "axe_y_cm": round(x[0] * 100, 2), "axe_z_cm": round(x[1] * 100, 2), "sens": x[2],
                    "retard_ms": round(x[3] * 1000), "duree_s": round(duree, 1), "coherence_jugee": round(coherence(x, juge), 4)})
        print(res[-1], flush=True)
    ref = res[0]
    for r in res:
        r["ecart_axe_cm"] = round(float(np.hypot(r["axe_y_cm"] - ref["axe_y_cm"], r["axe_z_cm"] - ref["axe_z_cm"])), 2)
        r["vitesse_x"] = round(ref["duree_s"] / max(r["duree_s"], 0.01), 1)
    json.dump(res, open(os.path.join(d, "etude-echantillon.json"), "w"), ensure_ascii=False)
    print("\n| pas | zone | points | axe y/z (cm) | retard | écart à la réf. | cohérence | temps | vitesse |")
    for r in res:
        print("| %d px | %s | %d | %.1f / %.1f | %d ms | %.1f cm | %.3f | %.0f s | ×%.1f |" % (r["pas_px"], r["zone"], r["points"], r["axe_y_cm"], r["axe_z_cm"], r["retard_ms"], r["ecart_axe_cm"], r["coherence_jugee"], r["duree_s"], r["vitesse_x"]))


if __name__ == "__main__":
    main()
