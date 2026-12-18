"""Kinect immobile, scène immobile : bruit du capteur et calage couleur/profondeur.

    python bruit.py /scans/<dossier>      (quelques secondes d'enregistrement sans rien bouger)

1. Bruit par pixel : écart-type dans le temps de chaque pixel, selon la distance ; loi σ = a·z² (défaut en disparité).
2. Marches de profondeur : pas entre valeurs distinctes qu'un pixel prend (quantification), selon la distance.
3. Trous qui clignotent : part des images où un pixel n'a pas de mesure.
4. Dérive : profondeur médiane de la scène au fil du temps.
5. Calage couleur ↔ profondeur : décalage (dx, dy) qui superpose le mieux les bords de l'image couleur moyenne et les
   sauts de profondeur (cadres, toile, meubles). 0 = bien calé.
Écrit bruit.json et bruit.png (carte de l'écart-type).
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
import cv2


def main():
    d = sys.argv[1].rstrip("/")
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png"))); couls = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    Z = np.stack([np.asarray(Image.open(p)).astype(np.float32) for p in profs])          # mm, 0 = pas de mesure
    n = len(Z); valide = Z > 0
    part = valide.mean(0)
    Zn = np.where(valide, Z, np.nan)
    med = np.nanmedian(Zn, 0); sd = np.nanstd(Zn, 0)
    stable = part > 0.95
    res = {"images": n, "pixels_stables_pct": round(100 * float(stable.mean()), 1),
           "pixels_qui_clignotent_pct": round(100 * float(((part > 0.05) & (part < 0.95)).mean()), 1)}
    # 1. bruit selon distance
    bins = np.arange(800, 4001, 250); table = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = stable & (med >= a) & (med < b)
        if m.sum() > 500:
            table.append([round((a + b) / 2000, 2), int(m.sum()), round(float(np.median(sd[m])), 2)])
    res["bruit_selon_distance"] = {"colonnes": ["z_m", "pixels", "ecart_type_median_mm"], "lignes": table}
    zz = np.array([t[0] for t in table]); ss = np.array([t[2] for t in table])
    if len(zz) >= 2:
        k = float(np.sum(ss * zz ** 2) / np.sum(zz ** 4)); res["loi_sigma_mm_egal_k_z2"] = round(k, 2)
    # 2. marches de profondeur
    marches = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = stable & (med >= a) & (med < b)
        if m.sum() > 500:
            idx = np.flatnonzero(m)[:: max(1, m.sum() // 400)]
            pas = []
            for i in idx:
                v = np.unique(Z[:, i // 640, i % 640]); v = v[v > 0]
                if len(v) > 1: pas.append(np.min(np.diff(v)))
            if pas: marches.append([round((a + b) / 2000, 2), round(float(np.median(pas)), 1)])
    res["marche_profondeur_mm"] = marches
    # 4. dérive
    zt = np.array([np.median(Z[i][stable]) for i in range(n)])
    res["derive_mm"] = {"debut": round(float(np.median(zt[:30])), 1), "fin": round(float(np.median(zt[-30:])), 1),
                        "pente_mm_par_min": round(float(np.polyfit(np.arange(n) / 30.0, zt, 1)[0] * 60), 2)}
    # 5. calage couleur / profondeur
    C = np.mean([np.asarray(Image.open(p).convert("L")).astype(np.float32) for p in couls[:: max(1, len(couls) // 60)]], 0)
    Cu = cv2.createCLAHE(3.0, (8, 8)).apply(np.clip(C, 0, 255).astype(np.uint8))
    bc = cv2.Canny(cv2.GaussianBlur(Cu, (5, 5), 0), 30, 90) > 0
    mz = np.nan_to_num(med, nan=0)
    gx = np.abs(np.diff(mz, axis=1, prepend=mz[:, :1])); gy = np.abs(np.diff(mz, axis=0, prepend=mz[:1]))
    bz = ((gx > 60) | (gy > 60)) & (mz > 0)
    bz = bz & (np.roll(mz, 1, 1) > 0) & (np.roll(mz, -1, 1) > 0) & (np.roll(mz, 1, 0) > 0) & (np.roll(mz, -1, 0) > 0)
    dist_c = cv2.distanceTransform((~bc).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(bz[20:-20, 20:-20]); ys += 20; xs += 20
    meilleur = None; grille = {}
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            v = float(np.mean(np.minimum(dist_c[ys + dy, xs + dx], 8)))
            grille[(dx, dy)] = v
            if meilleur is None or v < meilleur[0]: meilleur = (v, dx, dy)
    res["calage_couleur_profondeur"] = {"bords_profondeur": int(len(ys)), "decalage_px_dx_dy": [meilleur[1], meilleur[2]],
                                        "distance_moyenne_px_au_mieux": round(meilleur[0], 2),
                                        "distance_moyenne_px_sans_decalage": round(grille[(0, 0)], 2)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(os.path.join(d, "bruit.json"), "w"), ensure_ascii=False)
    v = np.clip(np.nan_to_num(sd) / 30.0, 0, 1); v[~stable] = 0
    rgb = np.stack([v, 1 - np.abs(v - 0.5) * 2, 1 - v], 2); rgb[~stable] = 0
    Image.fromarray((rgb * 255).astype(np.uint8)).save(os.path.join(d, "bruit.png"))
    sup = np.stack([Cu] * 3, 2).copy(); sup[bz] = [255, 0, 0]; sup[bc] = [0, 255, 0]
    Image.fromarray(sup).save(os.path.join(d, "calage.png"))


if __name__ == "__main__":
    main()
