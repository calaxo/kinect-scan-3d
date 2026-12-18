"""Trouve tout seul le plan de la pièce (murs, sol, plafond, grandes façades plates) et recale le scan dessus.
Méthode de Lee et al., « Joint Layout Estimation and Global Multi-View Registration for Indoor Reconstruction » (ICCV 2017).

    python plan_piece.py /scans/<dossier> [--base surfaces-edite] [--nom plan] [--tranche 150] [--tours 3]

Aucun coin à donner. À chaque tour :
  1. plan de la pièce, tiré du modèle actuel : la verticale (plafond), les deux directions des murs (à 90° l'une de l'autre,
     moyenne circulaire des normales horizontales), puis, pour chaque direction, les grands plans verticaux : pics de
     l'histogramme des positions des points dont la normale suit cette direction (au moins 0,8 m de long, 20 au plus) ;
     de même les grands plans horizontaux (sol, plafond, dessus de meubles). Tous ces plans sont exactement verticaux ou
     horizontaux, et les murs exactement à 90° entre eux.
  2. recalage : par tranche (≈ 10 s), une rotation autour de son centre et une translation ; contraintes :
       - collage entre tranches qui se recouvrent (couples de points, distance au plan, 2 cm) ;
       - chaque point d'une tranche qui touche un plan de la pièce (à moins de 12 cm, normale à moins de 20°) doit être
         SUR ce plan (1,5 cm) : un même mur ne peut plus être fait de morceaux décalés ou de travers ;
       - décalages raisonnables (1 m).
Écrit trajectoire-<nom>.json, etats, images, progression, edition-<nom>.json ([]), plan-<nom>.json (les plans trouvés, bilan).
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


def pics(s, poids_min, case=0.02, ecart=0.15, n_max=20):
    """positions des pics d'un histogramme de positions s (m), lissé, avec au moins poids_min points"""
    if len(s) == 0:
        return []
    lo = s.min() - 0.1
    brut = np.bincount(((s - lo) / case).astype(int)).astype(float)
    h = np.convolve(brut, np.ones(5), "same")          # points à ± 4 cm de chaque case
    ordre = np.argsort(h)[::-1]; res = []
    for k in ordre:
        if h[k] < poids_min or len(res) >= n_max:
            break
        x = lo + (k + 0.5) * case
        if all(abs(x - r) > ecart for r in res):
            res.append(x)
    return res


def main():
    d = sys.argv[1].rstrip("/")
    base, nom, T, tours = arg("--base", "surfaces-edite"), arg("--nom", "plan"), arg("--tranche", 150, int), arg("--tours", 3, int)
    s_pt, s_plan = 0.02, 0.015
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

    # --- nuages des tranches (repère du monde, poses de départ) ---
    tranches, P0, N0 = [], [], []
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
        tranches.append((a, b)); P0.append(np.asarray(nu.points).copy()); N0.append(np.asarray(nu.normals).copy())
    N = len(P0)
    centres = np.array([p.mean(0) for p in P0])
    print("tranches :", N, "|", round(time.time() - t0), "s", flush=True)

    # --- couples de points entre tranches (fixés une fois : la trajectoire de départ est déjà presque juste) ---
    nuages = []
    for p, nr in zip(P0, N0):
        nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)); nu.normals = o3d.utility.Vector3dVector(nr); nuages.append(nu)
    boites = [(p.min(0), p.max(0)) for p in P0]
    rng = np.random.default_rng(0)
    C_j, C_i, Pj, Qi, Ni = [], [], [], [], []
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
            sel = cor[rng.choice(len(cor), min(60, len(cor)), replace=False)]
            Pj.append(P0[j][sel[:, 0]]); Qi.append(P0[i][sel[:, 1]]); Ni.append(N0[i][sel[:, 1]]); C_j += [j] * len(sel); C_i += [i] * len(sel)
    Pj, Qi, Ni = np.concatenate(Pj), np.concatenate(Qi), np.concatenate(Ni); C_j, C_i = np.array(C_j), np.array(C_i)
    print("couples de collage :", len(Pj), "|", round(time.time() - t0), "s", flush=True)

    X = np.zeros((N, 6))

    def placer(X, pts, ks):
        Rs = Rot.from_rotvec(X[ks, :3]).as_matrix()
        return np.einsum("nij,nj->ni", Rs, pts - centres[ks]) + centres[ks] + X[ks, 3:]

    def tourner(X, vecs, ks):
        return np.einsum("nij,nj->ni", Rot.from_rotvec(X[ks, :3]).as_matrix(), vecs)

    bilan_tours = []
    for tour in range(tours):
        # --- 1. plan de la pièce à partir du modèle actuel ---
        ks_all = np.concatenate([np.full(len(p), k) for k, p in enumerate(P0)])
        Pw = placer(X, np.concatenate(P0), ks_all); Nw = tourner(X, np.concatenate(N0), ks_all)
        hz = Nw[np.abs(Nw[:, 1]) > 0.9]; up = -np.sign(hz[:, 1])[:, None] * hz; up = up.mean(0); up /= np.linalg.norm(up)  # y du calcul vers le bas
        e1 = np.cross(up, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
        h = Nw - np.outer(Nw @ up, up); mh = np.linalg.norm(h, axis=1) > 0.95
        th0 = np.angle(np.exp(4j * np.arctan2(h[mh] @ e2, h[mh] @ e1)).mean()) / 4
        w0 = np.cos(th0) * e1 + np.sin(th0) * e2; w1 = np.cross(up, w0)
        plans = []                                     # (normale unitaire, d) avec normale·x = d
        for dirn in (w0, w1, up):
            m = np.abs(Nw @ dirn) > 0.9
            s = Pw[m] @ dirn
            for x in pics(s, max(400, 0.004 * len(Pw))):
                # longueur du plan : étendue des points sur ce pic, dans le sens perpendiculaire
                proche = m & (np.abs(Pw @ dirn - x) < 0.04)
                autre = w1 if dirn is w0 else (w0 if dirn is w1 else w0)
                ext = np.ptp(Pw[proche] @ autre) if proche.sum() > 10 else 0
                if ext > 0.8:
                    plans.append((dirn, x))
        if "--enveloppe" in sys.argv:
            # Lee 2017 : seule l'enveloppe de la pièce compte (les deux plans extrêmes de chaque direction : 4 murs, sol,
            # plafond). Avec tous les plans, un mur de travers se lit comme plusieurs plans parallèles et reste en escalier.
            env = []
            for dirn in (w0, w1, up):
                xs = sorted(dd for nn, dd in plans if nn is dirn)
                if len(xs) >= 2:
                    env += [(dirn, xs[0]), (dirn, xs[-1])]
            plans = env
        print("tour %d : %d plans (%d verticaux, %d horizontaux), murs à %.1f°" % (tour + 1, len(plans), sum(1 for p in plans if p[0] is not up), sum(1 for p in plans if p[0] is up), np.degrees(th0)), flush=True)

        # --- points de chaque tranche qui touchent un plan ---
        A_k, A_p, A_n, A_d = [], [], [], []
        for k in range(N):
            pw = placer(X, P0[k], np.full(len(P0[k]), k)); nw = tourner(X, N0[k], np.full(len(P0[k]), k))
            # zone d'attraction : avec l'enveloppe, large au premier tour puis resserrée (un mur penché est tiré en entier)
            rayon = ([0.5, 0.25, 0.12] + [0.12] * 10)[tour] if "--enveloppe" in sys.argv else 0.12
            for (nn, dd) in plans:
                m = (np.abs(pw @ nn - dd) < rayon) & (np.abs(nw @ nn) > np.cos(np.radians(20)))
                idx = np.nonzero(m)[0]
                if len(idx) < 30:
                    continue
                idx = rng.choice(idx, min(80, len(idx)), replace=False)
                A_k += [k] * len(idx); A_p.append(P0[k][idx]); A_n += [nn] * len(idx); A_d += [dd] * len(idx)
        A_k = np.array(A_k); A_p = np.concatenate(A_p); A_n = np.array(A_n); A_d = np.array(A_d)

        def residus(x):
            Xx = x.reshape(N, 6)
            r1 = ((placer(Xx, Pj, C_j) - placer(Xx, Qi, C_i)) * tourner(Xx, Ni, C_i)).sum(1) / s_pt
            r2 = ((placer(Xx, A_p, A_k) * A_n).sum(1) - A_d) / s_plan
            return np.concatenate([r1, r2, Xx[:, 3:].ravel() / 1.0])
        nr = len(Pj) + len(A_p) + 3 * N
        S = lil_matrix((nr, 6 * N), dtype=int)
        for r_, (j, i) in enumerate(zip(C_j, C_i)):
            S[r_, 6 * j:6 * j + 6] = 1; S[r_, 6 * i:6 * i + 6] = 1
        o = len(Pj)
        for r_, k in enumerate(A_k):
            S[o + r_, 6 * k:6 * k + 6] = 1
        o += len(A_p)
        for k in range(N):
            S[o + 3 * k:o + 3 * k + 3, 6 * k + 3:6 * k + 6] = 1
        r0 = residus(X.ravel())
        sol = least_squares(residus, X.ravel(), jac_sparsity=S, loss="soft_l1", f_scale=2.0, method="trf", max_nfev=40)
        r1 = residus(sol.x)
        a, b = len(Pj), len(Pj) + len(A_p)
        med = lambda r, s: float(np.median(np.abs(r)) * s * 100)
        st = {"tour": tour + 1, "plans": len(plans), "points_sur_plans": int(len(A_p)),
              "collage_cm": [round(med(r0[:a], s_pt), 2), round(med(r1[:a], s_pt), 2)],
              "ecart_aux_plans_cm": [round(med(r0[a:b], s_plan), 2), round(med(r1[a:b], s_plan), 2)]}
        print("  collage %.1f -> %.1f cm | écart aux plans %.1f -> %.1f cm" % (st["collage_cm"][0], st["collage_cm"][1], st["ecart_aux_plans_cm"][0], st["ecart_aux_plans_cm"][1]), flush=True)
        bilan_tours.append(st)
        X = sol.x.reshape(N, 6)

    # dimensions de la pièce : plans verticaux extrêmes de chaque direction
    dims = {}
    for nomd, dirn in (("w0", w0), ("w1", w1)):
        xs = sorted(dd for nn, dd in plans if nn is dirn)
        dims[nomd] = round(xs[-1] - xs[0], 2) if len(xs) >= 2 else None
    hs = sorted(dd for nn, dd in plans if nn is up)
    dims["hauteur"] = round(hs[-1] - hs[0], 2) if len(hs) >= 2 else None
    print("étendue entre plans extrêmes (m) :", dims, flush=True)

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
    sn = "-" + nom
    json.dump([p.tolist() for p in nouvelles], open(os.path.join(d, "trajectoire" + sn + ".json"), "w"))
    json.dump(etats[:n], open(os.path.join(d, "etats" + sn + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images" + sn + ".json"), "w"))
    p2 = dict(prog); p2["corrige_par"] = "plan_piece.py (plan de la pièce trouvé seul + recalage dessus, Lee 2017), base " + base
    open(os.path.join(d, "progression" + sn + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    f_ed = os.path.join(d, "edition" + sn + ".json")
    if not os.path.exists(f_ed):
        open(f_ed, "w", encoding="utf-8").write("[]")
    ang = np.degrees(np.linalg.norm(X[:, :3], axis=1)); dep = np.linalg.norm(X[:, 3:], axis=1) * 100
    bilan = {"base": base, "tranches": N, "tours": bilan_tours, "etendue_m": dims,
             "plans": [[("w0" if nn is w0 else "w1" if nn is w1 else "haut"), round(float(dd), 3)] for nn, dd in plans],
             "rotation_mediane_deg": round(float(np.median(ang)), 2), "deplacement_median_cm": round(float(np.median(dep)), 1),
             "duree_s": round(time.time() - t0, 1)}
    json.dump(bilan, open(os.path.join(d, "plan" + sn + ".json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
