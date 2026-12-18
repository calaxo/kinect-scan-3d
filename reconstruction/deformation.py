"""Déformation de la profondeur selon la position dans l'image (auto-calibration sur surfaces planes).

Idée : un plafond et un mur nus sont plats. Dans chaque image, on prend les pixels qui tombent sur ces surfaces (repérés
grâce au modèle redressé et à la trajectoire), on ajuste un plan à CETTE image seule, et on garde l'écart de chaque pixel
à ce plan (en profondeur). Moyenné sur des centaines d'images où la surface passe partout dans le champ, cet écart donne
la déformation propre du capteur, pixel par pixel. Le plan propre à chaque image absorbe les erreurs de position.

Pièges de la pièce d'essai : une toile drapée occupe la moitié droite du grand mur (exclue : x > --x-toile) ;
murs et plafond en crépi (relief ~1-2 mm, sous le bruit du capteur) ; couleurs des LED changées (sans effet ici :
seule la profondeur sert).

Vérifications : (1) apprendre sur les images paires, tester sur les impaires ; (2) apprendre sur le plafond seul, tester
sur le mur seul (si c'est le capteur, la carte doit servir aux deux).

    python deformation.py /scans/<balayage> [--nom accel-icp-niv] [--x-toile -0.8]
Écrit deformation.json (carte en mm par case de 20 px, normalisée à 2 m) et deformation.png.
"""
import glob, json, os, sys
import numpy as np
import open3d as o3d


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


PAS, CASE = 4, 20                      # un pixel sur 4 ; cases de 20 px (32 × 24 cases)
NX, NY = 640 // CASE, 480 // CASE


def plans_modele(m):
    q = m.voxel_down_sample(0.02); plans = []
    for _ in range(6):
        (a, b, c, e), idx = q.segment_plane(0.02, 3, 1000)
        n = np.array([a, b, c]); s = np.linalg.norm(n); plans.append((n / s, e / s, len(idx))); q = q.select_by_index(idx, invert=True)
    hor = [p for p in plans if abs(p[0][1]) > 0.9]; ver = [p for p in plans if abs(p[0][2]) > 0.9]
    plafond = min(hor, key=lambda p: -p[1] / p[0][1]); mur = max(ver, key=lambda p: p[2])
    return plafond, mur


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp-niv", str); x_toile = arg("--x-toile", -0.8)
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + nom + ".json")))]
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png")))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    plafond, mur = plans_modele(o3d.io.read_point_cloud(os.path.join(d, nom + ".ply")))
    vv, uu = np.mgrid[PAS // 2:480:PAS, PAS // 2:640:PAS]
    xn, yn = (uu - cx) / fx, (vv - cy) / fy
    case = (vv // CASE) * NX + (uu // CASE)

    # échantillons : (image, surface 0=plafond 1=mur, case, z, écart relatif r/z²)
    E = []
    for i in range(0, min(len(poses), len(profs))):
        z = np.asarray(o3d.io.read_image(profs[i]))[vv, uu].astype(np.float64) / 1000.0
        ok = (z > 0.6) & (z < 4.0)
        X = np.stack([xn * z, yn * z, z], -1)
        W = X @ poses[i][:3, :3].T + poses[i][:3, 3]
        for s, (n, e, _) in enumerate((plafond, mur)):
            m = ok & (np.abs(W @ n + e) < 0.06)
            if s == 1: m &= (W[..., 0] < x_toile) & (W[..., 1] < 0.1)          # mur nu seulement : ni toile ni meubles
            if m.sum() < 400: continue
            P = X[m]
            for _ in range(3):                                                 # plan propre à l'image, robuste
                c0 = P.mean(0); _, _, vt = np.linalg.svd(P - c0, full_matrices=False); nn = vt[2]
                dist = (P - c0) @ nn; garde = np.abs(dist) < max(0.03, 3 * np.std(dist)); P = P[garde]
            # écart en profondeur le long du rayon : z_plan = (nn·c0) / (nn·(xn,yn,1))
            ray = np.stack([xn[m], yn[m], np.ones(m.sum())], 1)
            zp = (nn @ c0) / (ray @ nn); r = z[m] - zp
            g = np.abs(r) < 0.06
            E.append(np.stack([np.full(g.sum(), i), np.full(g.sum(), s), case[m][g], z[m][g], r[g] / z[m][g] ** 2], 1))
    E = np.concatenate(E); print("échantillons : %d (plafond %d, mur %d)" % (len(E), (E[:, 1] == 0).sum(), (E[:, 1] == 1).sum()), flush=True)

    def carte(sel):
        k = E[sel, 2].astype(int); v = E[sel, 3 + 1]
        C = np.full(NX * NY, np.nan)
        for c in np.unique(k):
            vv_ = v[k == c]
            if len(vv_) >= 30: C[c] = np.median(vv_)
        return C

    def score(C, sel):
        """écart-type des écarts (mm, ramené à 2 m) avant / après correction, sur les échantillons sel"""
        k = E[sel, 2].astype(int); v = E[sel, 4]; corr = np.nan_to_num(C[k])
        return 4000 * np.std(v), 4000 * np.std(v - corr), 4000 * np.mean(np.abs(v)), 4000 * np.mean(np.abs(v - corr))

    pair = E[:, 0] % 2 == 0
    res = {}
    for titre, app, test in (("paires → impaires", pair, ~pair), ("plafond → mur", E[:, 1] == 0, E[:, 1] == 1),
                             ("mur → plafond", E[:, 1] == 1, E[:, 1] == 0)):
        C = carte(app); a = score(C, test)
        res[titre] = {"ecart_type_avant_mm": round(a[0], 2), "ecart_type_apres_mm": round(a[1], 2),
                      "ecart_moyen_avant_mm": round(a[2], 2), "ecart_moyen_apres_mm": round(a[3], 2)}
        print("%-18s écart-type %.2f → %.2f mm   écart moyen %.2f → %.2f mm (à 2 m)" % ((titre,) + a), flush=True)
    C = carte(np.ones(len(E), bool))
    # dépendance à la distance : la carte vaut-elle de près comme de loin ? (relatif à z² si le défaut est en disparité)
    pres, loin = E[:, 3] < np.median(E[:, 3]), E[:, 3] >= np.median(E[:, 3])
    Cp, Cl = carte(pres), carte(loin); ok = ~np.isnan(Cp) & ~np.isnan(Cl)
    res["correlation_pres_loin"] = round(float(np.corrcoef(Cp[ok], Cl[ok])[0, 1]), 3) if ok.sum() > 10 else None
    res["z_median_m"] = round(float(np.median(E[:, 3])), 2)
    M = (C * 4000).reshape(NY, NX)
    res["carte_mm_a_2m"] = [[None if np.isnan(x) else round(float(x), 1) for x in ligne] for ligne in M]
    res["amplitude_mm_a_2m"] = [round(float(np.nanpercentile(M, 5)), 1), round(float(np.nanpercentile(M, 95)), 1)]
    print("près/loin corrélation %s ; amplitude p5..p95 %s mm à 2 m" % (res["correlation_pres_loin"], res["amplitude_mm_a_2m"]))
    json.dump(res, open(os.path.join(d, "deformation.json"), "w"), ensure_ascii=False)
    from PIL import Image
    v = np.clip((np.nan_to_num(M) + 10) / 20, 0, 1)
    rgb = np.stack([v, 1 - np.abs(v - 0.5) * 2, 1 - v], 2); rgb[np.isnan(M)] = 0.2
    Image.fromarray((rgb * 255).astype(np.uint8)).resize((640, 480), Image.NEAREST).save(os.path.join(d, "deformation.png"))


if __name__ == "__main__":
    main()
