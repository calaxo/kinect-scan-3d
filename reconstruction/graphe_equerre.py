"""Recolle les tranches d'un scan entre elles ET les tire vers une pièce d'équerre, dans un seul calcul.

    python graphe_equerre.py /scans/<dossier> [--base surfaces-edite] [--nom equerre2] [--tranche 150] [--sigma-mur 1.0]

Pourquoi : affiner_surfaces.py donne des murs nets mais la pièce part en losange (la dérive d'orientation se répartit sans
que rien ne sache que les murs sont à 90°) ; equerre.py tourne chaque tranche seule et décolle les surfaces. Ici :
  inconnues : pour chaque tranche, une petite rotation (autour de son centre) et une translation ;
  1. collage : pour chaque paire de tranches qui se recouvrent, des couples de points qui se correspondent (trouvés par ICP)
     doivent rester l'un sur l'autre (distance au plan, écart attendu 2 cm) ;
  2. équerre : les murs de chaque tranche doivent être à 90° près dans la direction des murs de la pièce (écart attendu
     --sigma-mur degrés), ses surfaces horizontales à l'horizontale (1°) ;
  3. la première tranche ne bouge pas (référence).
Moindres carrés robustes (scipy least_squares, perte « soft_l1 »), corrections interpolées entre centres de tranches.
"""
import json, os, sys, time
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot, Slerp

RG = o3d.pipelines.registration


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/")
    base, nom, T = arg("--base", "surfaces-edite"), arg("--nom", "equerre2"), arg("--tranche", 150, int)
    s_mur = np.radians(arg("--sigma-mur", 1.0, float)); s_hor = np.radians(1.0); s_pt = 0.02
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

    # --- nuages des tranches ---
    tranches, nuages = [], []
    for a in range(0, n, T):
        b = min(n, a + T); tous = []
        for i in range(a, b, 5):
            if etats[i] == 0:
                continue
            p = o3d.io.read_image(os.path.join(racine, origine[i][0], "depth", "%06d.png" % origine[i][1]))
            z = np.asarray(p)[vv, uu].astype(np.float64) / 1000.0
            ok = (z > 0.5) & (z < 3.5)
            c = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
            tous.append(c @ poses[i][:3, :3].T + poses[i][:3, 3])
        if not tous:
            continue
        nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(tous))).voxel_down_sample(0.03)
        if len(nu.points) < 2000:
            continue
        nu.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.09, 30))
        tranches.append((a, b)); nuages.append(nu)
    N = len(nuages)
    centres = np.array([np.asarray(nu.points).mean(0) for nu in nuages])
    print("tranches :", N, "|", round(time.time() - t0), "s", flush=True)

    # --- repère de la pièce (modèle entier) ---
    modele = o3d.io.read_point_cloud(os.path.join(d, base + ".ply")).voxel_down_sample(0.04)
    q = modele; up = np.array([0.0, -1.0, 0.0])
    for _ in range(6):
        (a_, b_, c_, _), idx = q.segment_plane(0.03, 3, 500)
        nn = np.array([a_, b_, c_]); nn /= np.linalg.norm(nn)
        if abs(nn[1]) > 0.8:
            up = nn if nn[1] < 0 else -nn; break
        q = q.select_by_index(idx, invert=True)
    e1 = np.cross(up, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    modele.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.12, 30))

    def murs(nrm):
        h = nrm - np.outer(nrm @ up, up); m = np.linalg.norm(h, axis=1) > 0.95
        if m.sum() < 300:
            return None, 0.0
        z = np.exp(4j * np.arctan2(h[m] @ e2, h[m] @ e1)).mean()
        return np.angle(z) / 4, abs(z)
    th0, _ = murs(np.asarray(modele.normals))

    # mesures d'équerre de chaque tranche (dans l'état actuel) : écart des murs (angle autour de la verticale) et bascule
    mes_mur, mes_hor = {}, {}
    for k, nu in enumerate(nuages):
        nrm = np.asarray(nu.normals)
        th, net = murs(nrm)
        if th is not None and net > 0.35:
            e = (th - th0 + np.pi / 4) % (np.pi / 2) - np.pi / 4
            if abs(e) < np.radians(20):
                mes_mur[k] = (e, net)
        hz = nrm[np.abs(nrm @ up) > 0.95]
        if len(hz) > 500:
            hz = hz * np.sign(hz @ up)[:, None]; mv = hz.mean(0); mv /= np.linalg.norm(mv)
            mes_hor[k] = np.cross(mv, up)          # petite rotation qui ramène la moyenne des normales sur la verticale

    # --- couples de points entre tranches qui se recouvrent ---
    boites = [(np.asarray(nu.points).min(0), np.asarray(nu.points).max(0)) for nu in nuages]
    arbres = [o3d.geometry.KDTreeFlann(nu) for nu in nuages]
    rng = np.random.default_rng(0)
    C_j, C_i, P_j, Q_i, N_i = [], [], [], [], []
    paires = 0
    for i in range(N):
        for j in range(i + 1, N):
            (a0, a1), (b0, b1) = boites[i], boites[j]
            if (np.minimum(a1, b1) - np.maximum(a0, b0) < 0.3).any():
                continue
            r = RG.registration_icp(nuages[j], nuages[i], 0.05, np.identity(4), RG.TransformationEstimationPointToPlane())
            if r.fitness < 0.25 and j != i + 1:
                continue
            cor = np.asarray(r.correspondence_set)
            if len(cor) < 50:
                continue
            paires += 1
            sel = cor[rng.choice(len(cor), min(80, len(cor)), replace=False)]
            P_j.append(np.asarray(nuages[j].points)[sel[:, 0]]); Q_i.append(np.asarray(nuages[i].points)[sel[:, 1]])
            N_i.append(np.asarray(nuages[i].normals)[sel[:, 1]]); C_j += [j] * len(sel); C_i += [i] * len(sel)
    P_j, Q_i, N_i = np.concatenate(P_j), np.concatenate(Q_i), np.concatenate(N_i)
    C_j, C_i = np.array(C_j), np.array(C_i)
    print("paires collées :", paires, "| couples de points :", len(P_j), "| tranches avec murs mesurés :", len(mes_mur), "|", round(time.time() - t0), "s", flush=True)

    km = sorted(mes_mur); kh = sorted(mes_hor)

    def residus(x):
        X = x.reshape(N, 6); Rs = Rot.from_rotvec(X[:, :3]).as_matrix()
        def place(pts, ks):
            return np.einsum("nij,nj->ni", Rs[ks], pts - centres[ks]) + centres[ks] + X[ks, 3:]
        pj, qi = place(P_j, C_j), place(Q_i, C_i)
        ni = np.einsum("nij,nj->ni", Rs[C_i], N_i)
        r1 = ((pj - qi) * ni).sum(1) / s_pt
        r2 = np.array([(mes_mur[k][0] + X[k, :3] @ up) * np.sqrt(mes_mur[k][1]) / s_mur for k in km])
        r3 = np.concatenate([(X[k, :3] - mes_hor[k]) - up * ((X[k, :3] - mes_hor[k]) @ up) for k in kh]) / s_hor if kh else np.zeros(0)
        r4 = X[0] / 1e-3
        return np.concatenate([r1, r2, r3, r4])

    nr = len(P_j) + len(km) + 3 * len(kh) + 6
    S = lil_matrix((nr, 6 * N), dtype=int)
    for r_, (j, i) in enumerate(zip(C_j, C_i)):
        S[r_, 6 * j:6 * j + 6] = 1; S[r_, 6 * i:6 * i + 6] = 1
    o = len(P_j)
    for t_, k in enumerate(km):
        S[o + t_, 6 * k:6 * k + 3] = 1
    o += len(km)
    for t_, k in enumerate(kh):
        S[o + 3 * t_:o + 3 * t_ + 3, 6 * k:6 * k + 3] = 1
    o += 3 * len(kh)
    S[o:o + 6, 0:6] = 1
    x0 = np.zeros(6 * N)
    r0 = residus(x0)
    sol = least_squares(residus, x0, jac_sparsity=S, loss="soft_l1", f_scale=2.0, method="trf", max_nfev=60, verbose=0)
    r1 = residus(sol.x)
    def morceaux(r):
        a = len(P_j); b = a + len(km)
        return (float(np.median(np.abs(r[:a])) * s_pt * 100), float(np.median(np.abs(r[a:b]) * s_mur) * 180 / np.pi if b > a else 0))
    (ca, ma), (cb, mb) = morceaux(r0), morceaux(r1)
    print("collage (écart médian) : %.1f -> %.1f cm | murs à l'équerre (écart médian pondéré) : %.1f -> %.1f°" % (ca, cb, ma, mb), flush=True)

    X = sol.x.reshape(N, 6)
    G = []
    for k in range(N):
        R = Rot.from_rotvec(X[k, :3]).as_matrix(); g = np.identity(4); g[:3, :3] = R; g[:3, 3] = centres[k] - R @ centres[k] + X[k, 3:]
        G.append(g)
    cs = np.array([(a + b) / 2 for a, b in tranches])
    sl = Slerp(cs, Rot.from_matrix([g[:3, :3] for g in G])); trs = np.array([g[:3, 3] for g in G])
    nouvelles = []
    for i in range(n):
        x = min(max(i, cs[0]), cs[-1])
        g = np.identity(4); g[:3, :3] = sl([x]).as_matrix()[0]; g[:3, 3] = [np.interp(x, cs, trs[:, k]) for k in range(3)]
        nouvelles.append(g @ poses[i])
    ang = np.degrees(np.linalg.norm(X[:, :3], axis=1)); dep = np.linalg.norm(X[:, 3:], axis=1) * 100

    sn = "-" + nom
    json.dump([p.tolist() for p in nouvelles], open(os.path.join(d, "trajectoire" + sn + ".json"), "w"))
    json.dump(etats[:n], open(os.path.join(d, "etats" + sn + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images" + sn + ".json"), "w"))
    p2 = dict(prog); p2["corrige_par"] = "graphe_equerre.py (collage des tranches + murs d'équerre), base " + base
    open(os.path.join(d, "progression" + sn + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    f_ed = os.path.join(d, "edition" + sn + ".json")
    if not os.path.exists(f_ed):
        open(f_ed, "w", encoding="utf-8").write("[]")
    bilan = {"base": base, "tranches": N, "paires": paires, "couples": int(len(P_j)), "collage_cm": [round(ca, 2), round(cb, 2)],
             "murs_deg": [round(ma, 2), round(mb, 2)], "rotation_mediane_deg": round(float(np.median(ang)), 2), "rotation_max_deg": round(float(ang.max()), 2),
             "deplacement_median_cm": round(float(np.median(dep)), 1), "deplacement_max_cm": round(float(dep.max()), 1), "duree_s": round(time.time() - t0, 1)}
    json.dump(bilan, open(os.path.join(d, "graphe" + sn + ".json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
