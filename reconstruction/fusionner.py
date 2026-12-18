"""Relie deux scans déjà calculés (et corrigés) en un seul : on cherche le déplacement qui pose le second sur le premier,
puis on écrit une trajectoire commune que refondre.py fond en un seul modèle.

    python fusionner.py /scans/<dossier1> <nom1> /scans/<dossier2> <nom2> [--nom bc] [--essais 6]

<nom1>, <nom2> : le modèle de chaque scan à utiliser (ex. geom-edite : fichiers geom-edite.ply, trajectoire-geom-edite.json…).
Écrit dans dossier1 : trajectoire-<nom>.json, etats-…, images-…, progression-…, edition-<nom>.json ([]), fusion-<nom>.json (le déplacement
trouvé et sa qualité). Ensuite : refondre.py /scans/<dossier1> --nom <nom>.

Recherche du déplacement : nuages allégés à 5 cm, points remarquables (FPFH) appariés par tirage (RANSAC), plusieurs essais ;
chacun est affiné en collant les surfaces (ICP 10 cm, puis 5, puis 2,5) ; on garde celui qui colle le plus de points, parmi ceux
qui laissent les deux verticales d'accord (les deux scans sont déjà redressés : plafond horizontal).
"""
import json, os, sys, time
import numpy as np
import open3d as o3d

R_ = o3d.pipelines.registration


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def charge(d, nom):
    s = "-" + nom
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + s + ".json")))]
    etats = json.load(open(os.path.join(d, "etats" + s + ".json")))
    images = json.load(open(os.path.join(d, "images" + s + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + s + ".json"), encoding="utf-8"))
    n = min(len(poses), len(etats), len(images))
    return poses[:n], etats[:n], images[:n], prog


def verticale(d, poses, images):
    racine = os.path.dirname(d)
    f = os.path.join(racine, images[0][0], "accel.csv")
    if not os.path.exists(f):
        return np.array([0.0, -1.0, 0.0])
    c = open(f).readline().split(",")
    g = np.array([-float(c[2]), -float(c[3]), float(c[4])]); g /= np.linalg.norm(g)
    return -(poses[0][:3, :3] @ g)


def prepare(ply, v):
    nu = o3d.io.read_point_cloud(ply).voxel_down_sample(v)
    nu.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(v * 2.5, 30))
    return nu


def main():
    d1, n1, d2, n2 = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].rstrip("/"), sys.argv[4]
    nom, essais = arg("--nom", "bc"), arg("--essais", 6, int)
    t0 = time.time()
    P1, E1, I1, prog1 = charge(d1, n1)
    P2, E2, I2, _ = charge(d2, n2)
    h1, h2 = verticale(d1, P1, I1), verticale(d2, P2, I2)

    v = 0.05
    A = prepare(os.path.join(d1, n1 + ".ply"), v)      # cible (premier scan)
    B = prepare(os.path.join(d2, n2 + ".ply"), v)      # source (second scan)
    fa = R_.compute_fpfh_feature(A, o3d.geometry.KDTreeSearchParamHybrid(v * 5, 100))
    fb = R_.compute_fpfh_feature(B, o3d.geometry.KDTreeSearchParamHybrid(v * 5, 100))
    A2, B2 = prepare(os.path.join(d1, n1 + ".ply"), 0.025), prepare(os.path.join(d2, n2 + ".ply"), 0.025)
    print("nuages :", len(A.points), "et", len(B.points), "points à 5 cm", flush=True)

    def affine(T):
        for dist, nu_a, nu_b in ((0.10, A, B), (0.05, A, B), (0.025, A2, B2)):
            r = R_.registration_icp(nu_b, nu_a, dist, T, R_.TransformationEstimationPointToPlane(), R_.ICPConvergenceCriteria(max_iteration=60))
            T = r.transformation
        return np.array(T), r.fitness, r.inlier_rmse

    resultats = []
    if "--T" in sys.argv:
        # déplacement imposé (fichier .npy d'un essai précédent, choisi à l'œil sur vue_fusion.py)
        T = np.load(arg("--T", ""))
        resultats.append((0.0, 0.0, float(np.degrees(np.arccos(np.clip(h1 @ (T[:3, :3] @ h2), -1, 1)))), T))
        essais = 0
    if "--plan" in sys.argv:
        # Les deux scans sont redressés : on met leurs plafonds à l'horizontale, puis on cherche à plat (vue de dessus) la rotation
        # et le décalage qui superposent leurs murs (corrélation d'images de murs, tous les degrés), et la hauteur par les plafonds/sols.
        def haut_de(nu, h):
            pts = np.asarray(nu.voxel_down_sample(0.05).points); best = None
            q = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
            for _ in range(6):
                if len(q.points) < 1000:
                    break
                (a, b, c, dd), idx = q.segment_plane(0.03, 3, 500)
                nn = np.array([a, b, c]); nn /= np.linalg.norm(nn)
                if abs(nn @ h) > np.cos(np.radians(25)) and (best is None or len(idx) > best[1]):
                    best = (nn if nn @ h > 0 else -nn, len(idx))
                q = q.select_by_index(idx, invert=True)
            return best[0] if best else h
        u1, u2 = haut_de(A, h1), haut_de(B, h2)

        def repere(u):
            x = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0]); x /= np.linalg.norm(x)
            return np.stack([x, np.cross(u, x), u])               # lignes : x, y à plat, z = haut
        M1, M2 = repere(u1), repere(u2)
        pa, na = np.asarray(A.points) @ M1.T, np.asarray(A.normals) @ M1.T
        pb, nb = np.asarray(B.points) @ M2.T, np.asarray(B.normals) @ M2.T
        g = 0.05
        lo = np.minimum(pa[:, :2].min(0), -4); taille = 256

        def image_murs(p, nrm, ang=0.0, centre=None):
            m = np.abs(nrm[:, 2]) < 0.3
            q = p[m, :2]
            if centre is not None:
                c, s = np.cos(ang), np.sin(ang); q = (q - centre) @ np.array([[c, s], [-s, c]])
            ij = np.floor((q - lo) / g).astype(int)
            ok = (ij >= 0).all(1) & (ij < taille).all(1)
            im = np.zeros((taille, taille)); np.add.at(im, (ij[ok, 0], ij[ok, 1]), 1)
            return np.log1p(im)
        Ia = image_murs(pa, na); Fa = np.fft.fft2(Ia)
        cb = pb[:, :2].mean(0)
        cand = []
        for deg in range(0, 360, 1):
            Ib = image_murs(pb, nb, np.radians(deg), cb)
            cc = np.real(np.fft.ifft2(Fa * np.conj(np.fft.fft2(Ib))))
            k = np.unravel_index(np.argmax(cc), cc.shape)
            cand.append((cc[k] / (np.linalg.norm(Ia) * np.linalg.norm(Ib) + 1e-9), deg, k))
        cand.sort(reverse=True)
        # hauteur : histogrammes des hauteurs des surfaces horizontales (plafond, sol, dessus de meubles)
        def histo(p, nrm):
            z = p[np.abs(nrm[:, 2]) > 0.8, 2]; return np.histogram(z, bins=np.arange(-6, 6, 0.02))[0].astype(float)
        ha, hb = histo(pa, na), histo(pb, nb)
        dz = (np.argmax(np.correlate(ha, hb, "full")) - (len(hb) - 1)) * 0.02
        vus = []
        for score, deg, (ki, kj) in cand:
            if any(min(abs(deg - v), 360 - abs(deg - v)) < 8 for v in vus):
                continue
            vus.append(deg)
            if len(vus) > 4:
                break
            di = ki if ki < taille / 2 else ki - taille; dj = kj if kj < taille / 2 else kj - taille
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            # point à plat de B : q' = (q - cb) @ Rm, puis décalé du pic de corrélation ; en vecteurs colonnes : Rm.T (q - cb) + k g
            Rm = np.array([[c, s], [-s, c]])
            L = np.identity(4); L[:2, :2] = Rm.T; L[:2, 3] = -Rm.T @ cb + np.array([di, dj]) * g; L[2, 3] = dz
            T0 = np.identity(4); T0[:3, :3] = M1.T @ L[:3, :3] @ M2; T0[:3, 3] = M1.T @ L[:3, 3]
            T, fit, rmse = affine(T0)
            ecart_v = float(np.degrees(np.arccos(np.clip(u1 @ (T[:3, :3] @ u2), -1, 1))))
            D = T @ np.linalg.inv(T0)
            resultats.append((fit, rmse, ecart_v, T))
            print("à plat %3d° (corrélation %.2f), hauteur %+.2f m : %.0f %% collés, %.1f cm, verticales à %.1f°, affinage %.0f cm"
                  % (deg, score, dz, fit * 100, rmse * 100, ecart_v, np.linalg.norm(D[:3, 3]) * 100), flush=True)
        essais = 0
    depart = arg("--depart", "")
    if depart:
        # point de départ tiré d'un ancien accrochage fait par reconstruire.py --suite (le second scan y a été suivi depuis le modèle
        # du premier) : pour les premières positions du second scan, pose dans l'accrochage × inverse de sa pose ici
        Pf = [np.array(p) for p in json.load(open(os.path.join(d1, "trajectoire-" + depart + ".json")))]
        Ef = json.load(open(os.path.join(d1, "etats-" + depart + ".json")))
        deb = json.load(open(os.path.join(d1, "progression-" + depart + ".json"), encoding="utf-8"))["debut_du_complement"]
        Ts = [Pf[deb + j] @ np.linalg.inv(P2[j]) for j in range(min(400, len(P2), len(Pf) - deb)) if E2[j] > 0 and Ef[deb + j] > 0]
        if Ts:
            # le plus central : celui dont la somme des écarts aux autres est la plus petite
            cout = [sum(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) + np.linalg.norm(Ta[:3, :3] - Tb[:3, :3]) for Tb in Ts[::5]) for Ta in Ts[::5]]
            T0 = Ts[::5][int(np.argmin(cout))]
            T, fit, rmse = affine(T0)
            ecart_v = float(np.degrees(np.arccos(np.clip(h1 @ (T[:3, :3] @ h2), -1, 1))))
            D = T @ np.linalg.inv(T0)
            resultats.append((fit, rmse, ecart_v, T))
            print("départ « %s » (%d positions) : %.0f %% collés, %.1f cm, verticales à %.1f°, l'affinage a bougé de %.0f cm"
                  % (depart, len(Ts), fit * 100, rmse * 100, ecart_v, np.linalg.norm(D[:3, 3]) * 100), flush=True)
            essais = 0
    for k in range(essais):
        g = R_.registration_ransac_based_on_feature_matching(
            B, A, fb, fa, True, v * 1.5, R_.TransformationEstimationPointToPoint(False), 3,
            [R_.CorrespondenceCheckerBasedOnEdgeLength(0.9), R_.CorrespondenceCheckerBasedOnDistance(v * 1.5)],
            R_.RANSACConvergenceCriteria(400000, 0.999))
        T, fit, rmse = affine(g.transformation)
        ecart_v = float(np.degrees(np.arccos(np.clip(h1 @ (T[:3, :3] @ h2), -1, 1))))
        resultats.append((fit, rmse, ecart_v, T))
        print("essai %d : %.0f %% des points collés à 2,5 cm, écart moyen %.1f cm, verticales à %.1f°" % (k + 1, fit * 100, rmse * 100, ecart_v), flush=True)
    # départage par la couleur (le ruban rouge/vert, les meubles) : écart de couleur moyen entre chaque point du second scan
    # et le point le plus proche du premier, à moins de 3 cm
    arbre = o3d.geometry.KDTreeFlann(A2); ca = np.asarray(A2.colors)
    def ecart_couleur(T):
        q = np.asarray(B2.points) @ T[:3, :3].T + T[:3, 3]; cq = np.asarray(B2.colors); e = []
        for i in range(0, len(q), 7):
            k, idx, d2 = arbre.search_knn_vector_3d(q[i], 1)
            if k and d2[0] < 0.03 ** 2:
                e.append(np.abs(ca[idx[0]] - cq[i]).mean())
        return float(np.mean(e)) if e else 1.0, len(e)
    resultats = [r + ecart_couleur(r[3]) for r in resultats]
    for r in resultats:
        print("  %.0f %% collés, verticales %.1f° : écart de couleur %.3f sur %d points" % (r[0] * 100, r[2], r[4], r[5]), flush=True)
    bons = [r for r in resultats if r[2] < 8] or resultats
    choix = arg("--choix", "couleur")
    fit, rmse, ecart_v, T = (min(bons, key=lambda r: r[4]) if choix == "couleur" else max(bons, key=lambda r: r[0]))[:4]
    for k, r in enumerate(resultats):
        np.save(os.path.join(d1, "fusion-%s-essai%d.npy" % (nom, k + 1)), r[3])
    # accord entre essais : combien d'essais tombent au même endroit que le meilleur (à 10 cm / 3° près)
    def proche(T2):
        D = T2 @ np.linalg.inv(T)
        return np.linalg.norm(D[:3, 3]) < 0.10 and np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))) < 3
    accord = sum(1 for r in resultats if proche(r[3]))
    print("retenu : %.0f %% collés, %.1f cm, verticales à %.1f°, %d essai(s) sur %d au même endroit" % (fit * 100, rmse * 100, ecart_v, accord, len(resultats)), flush=True)

    s = "-" + nom
    poses = P1 + [T @ p for p in P2]
    json.dump([p.tolist() for p in poses], open(os.path.join(d1, "trajectoire" + s + ".json"), "w"))
    json.dump(list(E1) + list(E2), open(os.path.join(d1, "etats" + s + ".json"), "w"))
    json.dump(list(I1) + list(I2), open(os.path.join(d1, "images" + s + ".json"), "w"))
    p2 = dict(prog1); p2["fusion"] = {"premier": [os.path.basename(d1), n1, len(P1)], "second": [os.path.basename(d2), n2, len(P2)]}
    p2["debut_du_complement"] = len(P1)
    open(os.path.join(d1, "progression" + s + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    f_ed = os.path.join(d1, "edition" + s + ".json")
    if not os.path.exists(f_ed):
        open(f_ed, "w", encoding="utf-8").write("[]")
    json.dump({"premier": [os.path.basename(d1), n1], "second": [os.path.basename(d2), n2], "T": T.tolist(), "colles": round(fit, 3),
               "ecart_cm": round(rmse * 100, 2), "verticales_deg": round(ecart_v, 2), "accord": [accord, len(resultats)], "depart": depart or None,
               "essais": [[round(r[0], 3), round(r[1] * 100, 2), round(r[2], 2), round(r[4], 4)] for r in resultats], "duree_s": round(time.time() - t0, 1)},
              open(os.path.join(d1, "fusion" + s + ".json"), "w"), ensure_ascii=False)
    print("fini en", round(time.time() - t0), "s ; positions :", len(P1), "+", len(P2), flush=True)


if __name__ == "__main__":
    main()
