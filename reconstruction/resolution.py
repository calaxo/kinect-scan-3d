"""Les points gagnés au fil du balayage sont-ils vrais ? (question de l'auteur : « rien ne bouge, pourquoi tu obtiens de
nouveaux points par rapport aux premières images, est-ce que ça augmente la résolution sans rajouter d'erreurs ? »)

Trois mesures, sans vérité terrain, sur le grand mur (avec la toile drapée : ses plis sont un vrai relief de 1-3 cm,
un bon test de détail) :
1. Couverture : part des cases du mur (1 cm) vues par la 1re image, puis cumul au fil des images.
2. Bruit et détail selon le nombre k d'images fondues : deux paquets disjoints de k images (A et B) donnent chacun une
   carte du relief du mur. Le bruit d'une carte = écart-type de (A−B)/√2 ; le vrai relief = ce que A et B ont en commun
   (corrélation A/B). Si fondre plus d'images ajoutait des erreurs, le bruit cesserait de baisser ou A et B divergeraient.
3. Erreurs de position : paquet « montée » contre paquet « descente » (mêmes vues, moments différents ; sensible au jeu
   moteur et à la dérive), et 1re moitié du temps contre 2e moitié.
Bonus : la quantification de la Kinect (pas de profondeur ~1,5 cm à 2,4 m) : une image seule ne voit que des marches ;
l'angle qui change déplace les marches, la moyenne les lisse (« tramage »).

    python resolution.py /scans/<balayage> [--nom accel-icp-niv] [--case 0.01]
Écrit resolution.json et resolution-<k>.png (cartes du relief).
"""
import glob, json, os, sys
import numpy as np
import open3d as o3d


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp-niv", str); r = arg("--case", 0.01)
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + nom + ".json")))]
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png"))); n = min(len(poses), len(profs))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    m = o3d.io.read_point_cloud(os.path.join(d, nom + ".ply"))
    q = m.voxel_down_sample(0.02); plans = []
    for _ in range(6):
        (a, b, c, e), idx = q.segment_plane(0.02, 3, 1000)
        nn = np.array([a, b, c]); s = np.linalg.norm(nn); plans.append((nn / s, e / s, len(idx))); q = q.select_by_index(idx, invert=True)
    nm, em, _ = max([p for p in plans if abs(p[0][2]) > 0.9], key=lambda p: p[2])
    vv, uu = np.mgrid[1:480:2, 1:640:2]; xn, yn = (uu - cx) / fx, (vv - cy) / fy
    X0, X1, Y0, Y1 = -2.05, 0.95, -1.55, 0.10                      # mur au-dessus des meubles
    NXc, NYc = int((X1 - X0) / r), int((Y1 - Y0) / r)
    cases, ecarts, zbrut = [], [], []
    for i in range(n):
        z = np.asarray(o3d.io.read_image(profs[i]))[vv, uu].astype(np.float64) / 1000.0
        ok = (z > 0.6) & (z < 4.0)
        W = np.stack([xn[ok] * z[ok], yn[ok] * z[ok], z[ok]], 1) @ poses[i][:3, :3].T + poses[i][:3, 3]
        dist = W @ nm + em
        g = (np.abs(dist) < 0.08) & (W[:, 0] > X0) & (W[:, 0] < X1) & (W[:, 1] > Y0) & (W[:, 1] < Y1)
        c = ((W[g, 1] - Y0) / r).astype(int) * NXc + ((W[g, 0] - X0) / r).astype(int)
        cases.append(c.astype(np.int32)); ecarts.append(dist[g].astype(np.float32)); zbrut.append(z[ok][g].astype(np.float32))
    print("images %d, points sur le mur par image ~%d" % (n, np.median([len(c) for c in cases])), flush=True)

    # 1. couverture
    vu = np.zeros(NXc * NYc, bool); couv = []
    tout = np.zeros(NXc * NYc, bool)
    for c in cases: tout[c] = True
    for i, c in enumerate(cases):
        vu[c] = True
        if i in (0, 1, 4, 9, 49, 99, 199, 499, n - 1): couv.append([i + 1, round(float(vu.sum() / tout.sum()), 3)])
    print("couverture cumulée (images, part du mur final) :", couv, flush=True)

    def carte(ids):
        s = np.zeros(NXc * NYc); k = np.zeros(NXc * NYc)
        for i in ids: np.add.at(s, cases[i], ecarts[i]); np.add.at(k, cases[i], 1)
        return np.where(k > 0, s / np.maximum(k, 1), np.nan), k

    def comparer(A, B):
        ok = ~np.isnan(A) & ~np.isnan(B)
        a, b = A[ok] - np.mean(A[ok]), B[ok] - np.mean(B[ok])
        return {"cases_communes": int(ok.sum()), "bruit_mm": round(1000 * float(np.std(a - b)) / np.sqrt(2), 2),
                "relief_mm": round(1000 * float(np.std((a + b) / 2)), 2), "correlation": round(float(np.corrcoef(a, b)[0, 1]), 3)}

    # 2. selon k : paquets disjoints répartis sur tout le balayage (A = rangs pairs d'un tirage, B = impairs)
    rng = np.random.default_rng(0); res = {"couverture": couv, "selon_k": []}
    from PIL import Image
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, n // 2):
        stats = []
        for essai in range(5 if k < 64 else 2):
            perm = rng.permutation(n); A, _ = carte(perm[:k]); B, _ = carte(perm[k:2 * k]); stats.append(comparer(A, B))
        moy = {cle: round(float(np.mean([s[cle] for s in stats])), 3) for cle in stats[0]}; moy["k"] = k
        res["selon_k"].append(moy); print("k=%4d  %s" % (k, moy), flush=True)
        if k in (1, 16, n // 2):
            M = carte(perm[:k])[0].reshape(NYc, NXc); v = np.clip((np.nan_to_num(M) + 0.03) / 0.06, 0, 1)
            rgb = np.stack([v, 1 - np.abs(v - 0.5) * 2, 1 - v], 2); rgb[np.isnan(M)] = 0
            Image.fromarray((rgb * 255).astype(np.uint8)).resize((NXc * 3, NYc * 3), Image.NEAREST).save(os.path.join(d, "resolution-%d.png" % k))

    # 3. erreurs de position : montée contre descente, début contre fin
    b = json.load(open(os.path.join(d, "balayage.json"))); a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    t = a[:n, 1] - a[0, 1]; c = np.array(b["consignes"])
    idx = np.clip(np.searchsorted(c[:, 0], t, side="right") - 1, 0, None); cons = c[idx, 1]
    sens = np.sign(np.gradient(np.convolve(np.pad(cons, 20, mode="edge"), np.ones(41) / 41, mode="valid")))
    mo, de = np.where(sens > 0)[0], np.where(sens < 0)[0]
    res["montee_contre_descente"] = comparer(carte(mo)[0], carte(de)[0]); res["montee_contre_descente"]["images"] = [len(mo), len(de)]
    res["debut_contre_fin"] = comparer(carte(range(n // 2))[0], carte(range(n // 2, n))[0])
    res["pairs_contre_impairs"] = comparer(carte(range(0, n, 2))[0], carte(range(1, n, 2))[0])
    for cle in ("montee_contre_descente", "debut_contre_fin", "pairs_contre_impairs"): print(cle, res[cle], flush=True)

    # bonus : quantification. Profondeurs brutes distinctes dans une image vs écarts fondus
    zz = np.concatenate(zbrut[:50]); zz = zz[(zz > 2.3) & (zz < 2.5)]
    pas = np.diff(np.unique(np.round(zz * 1000)))
    res["pas_profondeur_brute_mm_vers_2m4"] = float(np.median(pas)) if len(pas) else None
    print("pas de profondeur brute vers 2,4 m : %s mm" % res["pas_profondeur_brute_mm_vers_2m4"])
    json.dump(res, open(os.path.join(d, "resolution.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
