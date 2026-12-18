"""Remet la pièce d'équerre : murs à 90° les uns des autres, plafond horizontal, sans déplacer les morceaux.

    python equerre.py /scans/<dossier> [--base surfaces-edite] [--nom equerre] [--tranche 150]

1. Repère de la pièce, tiré du modèle entier : la verticale (normale du plus grand plan à peu près horizontal) et la direction
   des murs (moyenne circulaire, à 90° près, des normales horizontales de tous les points).
2. Chaque tranche de --tranche positions refait son nuage (comme affiner_surfaces.py) et mesure son propre écart : angle de ses
   murs à 90° près par rapport aux murs de la pièce, et bascule de ses surfaces horizontales.
3. La tranche est tournée de cet écart AUTOUR DE SON CENTRE (elle reste à sa place) ; corrections interpolées entre centres.
Contrôle : écart médian des murs à l'équerre, avant et après, sur tous les points du modèle.
"""
import json, os, sys, time
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as Rot, Slerp


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def normales(pts, v=0.03):
    nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(v)
    nu.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(v * 3, 30))
    return np.asarray(nu.points), np.asarray(nu.normals)


def main():
    d = sys.argv[1].rstrip("/")
    base, nom, T = arg("--base", "surfaces-edite"), arg("--nom", "equerre"), arg("--tranche", 150, int)
    sb = "-" + base
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + sb + ".json")))]
    etats = json.load(open(os.path.join(d, "etats" + sb + ".json")))
    origine = json.load(open(os.path.join(d, "images" + sb + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + sb + ".json"), encoding="utf-8"))
    n = min(len(poses), len(etats), len(origine))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    racine = os.path.dirname(d)
    vv, uu = np.mgrid[4:480:8, 4:640:8]
    t0 = time.time()

    # 1. repère de la pièce
    modele = o3d.io.read_point_cloud(os.path.join(d, base + ".ply")).voxel_down_sample(0.04)
    q = modele; up = None
    for _ in range(6):
        (a, b, c, dd), idx = q.segment_plane(0.03, 3, 500)
        nn = np.array([a, b, c]); nn /= np.linalg.norm(nn)
        if abs(nn[1]) > 0.8:                               # repère du calcul : y vers le bas
            up = nn if nn[1] < 0 else -nn; break
        q = q.select_by_index(idx, invert=True)
    if up is None:
        up = np.array([0.0, -1.0, 0.0])
    e1 = np.cross(up, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)

    def angle_murs(nrm, poids=None):
        """direction des murs à 90° près (radians, dans [−π/4, π/4]) et sa netteté (0 à 1)"""
        h = nrm - np.outer(nrm @ up, up); m = np.linalg.norm(h, axis=1) > 0.95
        if m.sum() < 300:
            return None, 0.0
        th = np.arctan2(h[m] @ e2, h[m] @ e1)
        z = np.exp(4j * th).mean()
        return np.angle(z) / 4, abs(z)

    P, N = normales(np.asarray(modele.points), 0.04)
    th0, net0 = angle_murs(N)
    def ecart_global(Nn):
        h = Nn - np.outer(Nn @ up, up); m = np.linalg.norm(h, axis=1) > 0.95
        th = np.arctan2(h[m] @ e2, h[m] @ e1) - th0
        return float(np.median(np.abs(((np.degrees(th) + 45) % 90) - 45)))
    avant = ecart_global(N)
    print("pièce : murs à %.1f°, netteté %.2f, écart médian des murs à l'équerre %.1f°" % (np.degrees(th0), net0, avant), flush=True)
    if "--controle" in sys.argv:
        return

    # 2. écart de chaque tranche
    mesures = []
    for a in range(0, n, T):
        b = min(n, a + T); tous = []
        for i in range(a, b, 5):
            if etats[i] == 0:
                continue
            p = o3d.io.read_image(os.path.join(racine, origine[i][0], "depth", "%06d.png" % origine[i][1]))
            z = np.asarray(p)[vv, uu].astype(np.float64) / 1000.0
            ok = (z > 0.5) & (z < 3.5)
            cc = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
            tous.append(cc @ poses[i][:3, :3].T + poses[i][:3, 3])
        if not tous:
            continue
        pts, nrm = normales(np.concatenate(tous))
        if len(pts) < 2000:
            continue
        centre = pts.mean(0)
        R = np.identity(3); poids = 0
        # bascule : normales presque verticales -> leur moyenne doit être la verticale
        hz = nrm[np.abs(nrm @ up) > 0.95]
        if len(hz) > 500:
            hz = hz * np.sign(hz @ up)[:, None]; mv = hz.mean(0); mv /= np.linalg.norm(mv)
            ax = np.cross(mv, up); s = np.linalg.norm(ax)
            if 1e-6 < s < np.sin(np.radians(12)):
                R = Rot.from_rotvec(ax / s * np.arcsin(s)).as_matrix(); poids += 1
        th, net = angle_murs(nrm @ R.T)
        if th is not None and net > 0.35:
            e = th - th0
            e = (e + np.pi / 4) % (np.pi / 2) - np.pi / 4
            if abs(e) < np.radians(15):
                R = Rot.from_rotvec(up * (-e)).as_matrix() @ R; poids += 1
        if poids:
            G = np.identity(4); G[:3, :3] = R; G[:3, 3] = centre - R @ centre
            mesures.append(((a + b) / 2, G))
    print("tranches mesurées :", len(mesures), "|", round(time.time() - t0), "s", flush=True)
    if len(mesures) < 2:
        raise SystemExit("pas assez de tranches mesurées")
    cs = np.array([c for c, _ in mesures])
    sl = Slerp(cs, Rot.from_matrix([G[:3, :3] for _, G in mesures])); trs = np.array([G[:3, 3] for _, G in mesures])
    nouvelles = []
    for i in range(n):
        x = min(max(i, cs[0]), cs[-1])
        g = np.identity(4); g[:3, :3] = sl([x]).as_matrix()[0]; g[:3, 3] = [np.interp(x, cs, trs[:, k]) for k in range(3)]
        nouvelles.append(g @ poses[i])
    angles = [float(np.degrees(Rot.from_matrix(G[:3, :3]).magnitude())) for _, G in mesures]

    sn = "-" + nom
    json.dump([p.tolist() for p in nouvelles], open(os.path.join(d, "trajectoire" + sn + ".json"), "w"))
    json.dump(etats[:n], open(os.path.join(d, "etats" + sn + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images" + sn + ".json"), "w"))
    p2 = dict(prog); p2["corrige_par"] = "equerre.py (murs à 90°, plafond horizontal, par tranche autour de son centre), base " + base
    open(os.path.join(d, "progression" + sn + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    f_ed = os.path.join(d, "edition" + sn + ".json")
    if not os.path.exists(f_ed):
        open(f_ed, "w", encoding="utf-8").write("[]")
    bilan = {"base": base, "murs_avant_deg": round(avant, 2), "tranches_mesurees": len(mesures), "rotation_mediane_deg": round(float(np.median(angles)), 2),
             "rotation_max_deg": round(float(max(angles)), 2), "duree_s": round(time.time() - t0, 1)}
    json.dump(bilan, open(os.path.join(d, "equerre" + sn + ".json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
