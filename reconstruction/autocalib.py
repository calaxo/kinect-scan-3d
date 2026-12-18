"""Séparer la déformation du capteur et le relief réel des surfaces (Kinect posée de biais par l'auteur).

Modèle, pour chaque mesure (image i, pixel p, endroit s de la surface) :
    écart au plan = D(p) + S(s) + F_i(p) + bruit
  D : déformation propre du capteur, par case de 20 × 20 px (ce qu'on cherche) ;
  S : relief réel de la surface (toile drapée, crépi, bosses), par case de 2 cm sur le mur ou le plafond ;
  F_i : petit plan propre à l'image i (a + b·u + c·v) qui absorbe les erreurs de position.
Résolution par moindres carrés alternés (médianes, donc robustes) : on estime tour à tour F, D, S.
Le système n'a de solution que si un même endroit de la surface passe par plusieurs pixels différents : c'est vrai
avec la Kinect penchée sur le côté (le balayage vertical traverse le mur en biais), faux avec la Kinect droite.
D est défini à un plan près (le plan est pris par F) : on le ramène à moyenne et pente nulles.

Tests :
 1. Validation croisée : D et S appris sur les images paires, appliqués aux impaires (on n'ajuste sur celles-ci que F).
 2. Le vrai test « capteur » : D appris sur le mur seul contre D appris sur le plafond seul : corrélation.
 3. Le même calcul sur le balayage avec la Kinect droite (--compare) doit échouer ou donner une carte différente.

    python autocalib.py /scans/<balayage> [--nom accel-icp-niv] [--iter 8]
Écrit autocalib.json et autocalib.png (D : carte du capteur).
"""
import glob, json, os, sys
import numpy as np
import open3d as o3d


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


PAS, CASE, CS = 4, 20, 0.02
NX, NY = 640 // CASE, 480 // CASE


def plans_modele(chemin):
    m = o3d.io.read_point_cloud(chemin).voxel_down_sample(0.02); plans = []; q = m
    for _ in range(6):
        (a, b, c, e), idx = q.segment_plane(0.02, 3, 1000)
        n = np.array([a, b, c]); s = np.linalg.norm(n); plans.append((n / s, e / s, len(idx))); q = q.select_by_index(idx, invert=True)
    hor = [p for p in plans if abs(p[0][1]) > 0.9]; ver = [p for p in plans if abs(p[0][1]) < 0.2]
    return min(hor, key=lambda p: -p[1] / p[0][1]), max(ver, key=lambda p: p[2])


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp-niv", str); n_iter = arg("--iter", 8, int)
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + nom + ".json")))]
    imgs = json.load(open(os.path.join(d, "images-" + nom + ".json")))
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png")))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    plafond, mur = plans_modele(os.path.join(d, nom + ".ply"))
    vv, uu = np.mgrid[PAS // 2:480:PAS, PAS // 2:640:PAS]
    xn, yn = (uu - cx) / fx, (vv - cy) / fy
    casep = ((vv // CASE) * NX + (uu // CASE)).ravel()
    un, vn = ((uu - 320) / 320.0).ravel(), ((vv - 240) / 240.0).ravel()
    I, Sf, Pc, Sc, R, U, V, CI, ZZ = [], [], [], [], [], [], [], [], []
    for k in range(0, len(imgs), 2):
        num = imgs[k][1]
        z = (np.asarray(o3d.io.read_image(profs[num]))[vv, uu].astype(np.float64) / 1000.0).ravel()
        ok = (z > 0.6) & (z < 3.5)
        X = np.stack([xn.ravel() * z, yn.ravel() * z, z], 1)
        W = X @ poses[k][:3, :3].T + poses[k][:3, 3]
        ray = np.stack([xn.ravel(), yn.ravel(), np.ones(z.size)], 1); ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        for s, (n, e, _) in enumerate((plafond, mur)):
            dist = W @ n + e
            nc = poses[k][:3, :3].T @ n; cosi = np.abs(ray @ nc)
            m = ok & (np.abs(dist) < 0.06) & (cosi > 0.45)                      # pas de mesures rasantes (> 63°)
            if m.sum() < 300: continue
            # coordonnées 2D sur la surface → case de 2 cm
            a1 = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(n, a1)
            cs = np.floor(np.stack([W[m] @ a1, W[m] @ a2], 1) / CS).astype(np.int64)
            sid = (cs[:, 0] + 100000) * 200000 + (cs[:, 1] + 100000) + s * 10 ** 12
            r = -dist[m] / cosi[m]                                               # écart en profondeur (m), > 0 = trop loin
            I.append(np.full(m.sum(), k)); Sf.append(np.full(m.sum(), s)); Pc.append(casep[m]); Sc.append(sid); R.append(r); U.append(un[m]); V.append(vn[m]); CI.append(cosi[m]); ZZ.append(z[m])
    I, Sf, Pc, Sc, R, U, V, CI, ZZ = map(np.concatenate, (I, Sf, Pc, Sc, R, U, V, CI, ZZ))
    _, Sc = np.unique(Sc, return_inverse=True)
    print("mesures %d ; images %d ; cases surface %d ; plafond %d, mur %d" % (len(R), len(np.unique(I)), Sc.max() + 1, (Sf == 0).sum(), (Sf == 1).sum()), flush=True)
    # combien de cases pixel différentes voient chaque endroit ? (condition de solubilité)
    paires = np.unique(np.stack([Sc, Pc], 1), axis=0)
    vues = np.bincount(paires[:, 0]); print("cases pixel différentes par endroit de surface : médiane %d" % np.median(vues), flush=True)

    def med_par(cle, v, n):
        o = np.argsort(cle, kind="stable"); c, v = cle[o], v[o]
        b = np.flatnonzero(np.r_[True, c[1:] != c[:-1], True])
        out = np.zeros(n); cnt = np.zeros(n, int)
        for a_, b_ in zip(b[:-1], b[1:]):
            out[c[a_]] = np.median(v[a_:b_]); cnt[c[a_]] = b_ - a_
        return out, cnt

    def ajuster(sel, avec_D=True, D0=None, S0=None, iters=n_iter):
        D = np.zeros(NX * NY) if D0 is None else D0.copy(); S = np.zeros(Sc.max() + 1) if S0 is None else S0.copy()
        apprendre = D0 is None
        F = np.zeros(len(R))
        for it in range(iters if apprendre else 2):
            # F : plan par image
            res = R - (D[Pc] if avec_D else 0) - S[Sc]
            A = np.stack([np.ones(len(R)), U, V], 1)[sel]; g = I[sel]; ng = I.max() + 1
            AtA = np.zeros((ng, 3, 3)); Atb = np.zeros((ng, 3))
            np.add.at(AtA, g, A[:, :, None] * A[:, None, :]); np.add.at(Atb, g, A * res[sel][:, None])
            co = np.linalg.solve(AtA + 1e-6 * np.eye(3), Atb[..., None])[..., 0]
            F[sel] = (A * co[g]).sum(1)
            if not apprendre: continue
            # S : relief de la surface
            S_, c_ = med_par(Sc[sel], (R - (D[Pc] if avec_D else 0) - F)[sel], Sc.max() + 1); S = np.where(c_ >= 3, S_, 0)
            if avec_D:
                D_, c_ = med_par(Pc[sel], (R - S[Sc] - F)[sel], NX * NY); D = np.where(c_ >= 30, D_, 0)
                # D défini à un plan près : retirer moyenne et pentes
                gx, gy = np.meshgrid(np.arange(NX), np.arange(NY)); A = np.stack([np.ones(NX * NY), gx.ravel(), gy.ravel()], 1)
                okD = c_ >= 30; co, *_ = np.linalg.lstsq(A[okD], D[okD], rcond=None); D = np.where(okD, D - A @ co, 0)
        e = R - (D[Pc] if avec_D else 0) - S[Sc] - F
        return D, S, float(np.std(e[sel]) * 1000)

    # hypothèse : l'erreur dépend de l'angle de vue (incidence) et de la distance, pas du pixel
    if "--incidence" in sys.argv:
        D0, S0, _ = ajuster(np.ones(len(R), bool), avec_D=False)
        F0 = np.zeros(len(R))
        resid = R - S0[Sc]
        # F par image refait sans D
        A = np.stack([np.ones(len(R)), U, V], 1); ng = I.max() + 1
        AtA = np.zeros((ng, 3, 3)); Atb = np.zeros((ng, 3)); np.add.at(AtA, I, A[:, :, None] * A[:, None, :]); np.add.at(Atb, I, A * resid[:, None])
        co = np.linalg.solve(AtA + 1e-6 * np.eye(3), Atb[..., None])[..., 0]; e = resid - (A * co[I]).sum(1)
        tab = []
        for surf in (0, 1):
            for a_ in np.arange(0, 70, 10):
                m = (Sf == surf) & (np.degrees(np.arccos(CI)) >= a_) & (np.degrees(np.arccos(CI)) < a_ + 10)
                if m.sum() > 2000: tab.append([["plafond", "mur"][surf], int(a_), int(m.sum()), round(float(np.median(e[m])) * 1000, 2), round(float(np.std(e[m])) * 1000, 1)])
        for t in tab: print("%-8s incidence %2d-%2d° : %8d mesures, écart médian %+6.2f mm, σ %.1f mm" % (t[0], t[1], t[1] + 10, t[2], t[3], t[4]))
        json.dump(tab, open(os.path.join(d, "autocalib-incidence.json"), "w"), ensure_ascii=False)
        return
    pair = (I // 2) % 2 == 0; imp = ~pair
    res = {}
    D, S, e_app = ajuster(pair)
    _, _, e_sans = ajuster(imp, avec_D=False, D0=np.zeros(NX * NY), S0=S)
    _, _, e_avec = ajuster(imp, avec_D=True, D0=D, S0=S)
    res["validation_croisee"] = {"ecart_type_test_sans_D_mm": round(e_sans, 2), "avec_D_mm": round(e_avec, 2), "apprentissage_mm": round(e_app, 2)}
    print("validation croisée (impaires) : écart-type %.2f mm sans correction capteur → %.2f mm avec" % (e_sans, e_avec), flush=True)
    Dm, _, _ = ajuster(Sf == 1); Dp, _, _ = ajuster(Sf == 0)
    ok = (Dm != 0) & (Dp != 0)
    cor = float(np.corrcoef(Dm[ok], Dp[ok])[0, 1]) if ok.sum() > 20 else None
    res["mur_contre_plafond"] = {"cases_communes": int(ok.sum()), "correlation": None if cor is None else round(cor, 3),
                                 "amplitude_mur_mm": round(float(np.std(Dm[Dm != 0])) * 1000, 2), "amplitude_plafond_mm": round(float(np.std(Dp[Dp != 0])) * 1000, 2)}
    print("D mur contre D plafond :", res["mur_contre_plafond"], flush=True)
    Dt, _, _ = ajuster(np.ones(len(R), bool))
    M = (Dt * 1000).reshape(NY, NX)
    res["carte_mm"] = np.round(M, 1).tolist(); res["amplitude_p5_p95_mm"] = [round(float(np.percentile(M[M != 0], 5)), 1), round(float(np.percentile(M[M != 0], 95)), 1)]
    res["cases_pixel_par_endroit_mediane"] = int(np.median(vues))
    json.dump(res, open(os.path.join(d, "autocalib.json"), "w"), ensure_ascii=False)
    from PIL import Image
    v = np.clip((M + 8) / 16, 0, 1); rgb = np.stack([v, 1 - np.abs(v - 0.5) * 2, 1 - v], 2); rgb[M == 0] = 0.2
    Image.fromarray((rgb * 255).astype(np.uint8)).resize((640, 480), Image.NEAREST).save(os.path.join(d, "autocalib.png"))
    print(json.dumps({k: v for k, v in res.items() if k != "carte_mm"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
