"""Colorimétrie de la caméra couleur de la Kinect avec l'écran du portable (demande de l'auteur).

Le portable affiche plein écran une suite de couleurs connues (2 s chacune, après 4 s de noir et 1 s de blanc pour la
synchro). On lit la couleur moyenne de l'écran dans l'image Kinect pendant la seconde centrale de chaque palier.
- Gris 0..255 : courbe de réponse de chaque canal (ce que la Kinect rend pour un gris donné) ;
- Couleurs : matrice 3 × 3 (sur valeurs linéarisées) qui ramène les couleurs Kinect aux couleurs affichées ;
  erreur de couleur avant/après en ΔE (CIE76, Lab) : ~2 = à peine visible, > 10 = nettement faux.
Attention : on mesure la chaîne écran + caméra (l'écran a ses propres défauts) ; l'écran émet sa lumière, donc les LED
de la pièce ne changent pas ces couleurs (contrairement au mur).

    python couleurs.py /scans/<dossier> [--zone x0,y0,x1,y1]
Écrit couleurs.json et couleurs.png (pastilles : affichée | vue par la Kinect | corrigée).
"""
import glob, json, os, sys
import numpy as np
from PIL import Image

SEQ = [(g, g, g) for g in (0, 32, 64, 96, 128, 160, 192, 224, 255)] + [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (0, 255, 255), (255, 0, 255),
    (255, 255, 0), (255, 128, 0), (224, 172, 140), (128, 0, 255), (0, 128, 128), (128, 128, 0), (255, 255, 255)]


def srgb_lin(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(rgb):
    l = srgb_lin(np.clip(rgb, 0, 255))
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = l @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def main():
    d = sys.argv[1].rstrip("/")
    zone = [int(x) for x in (sys.argv[sys.argv.index("--zone") + 1].split(",") if "--zone" in sys.argv else (205, 350, 265, 410))]
    couls = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=","); t = a[:len(couls), 1] - a[0, 1]
    x0, y0, x1, y1 = zone
    moy = np.array([np.asarray(Image.open(f).convert("RGB"))[y0:y1, x0:x1].reshape(-1, 3).mean(0) for f in couls])
    lum = moy.mean(1)
    # synchro : le blanc d'1 s après au moins 3 s de noir = première montée forte après un plateau sombre
    seuil = (np.percentile(lum, 5) + np.percentile(lum, 95)) / 2
    i_blanc = None
    for i in range(len(lum)):
        avant = (t > t[i] - 3.5) & (t < t[i] - 0.2)
        if lum[i] > seuil and avant.sum() > 30 and np.percentile(lum[avant], 95) < 12:          # vrai noir avant
            i_blanc = i; break
    if i_blanc is None: raise SystemExit("top de synchro (blanc après noir) introuvable")
    t0 = t[i_blanc] + 1.0                                           # début du 1er palier coloré
    mes = []
    for k in range(len(SEQ)):
        m = (t > t0 + 2 * k + 0.6) & (t < t0 + 2 * k + 1.5)
        mes.append(np.median(moy[m], 0) if m.sum() > 5 else [np.nan] * 3)
    mes = np.array(mes); vrai = np.array(SEQ, float)
    print("synchro à t = %.2f s (image %d) ; paliers mesurés : %d" % (t[i_blanc], i_blanc, np.isfinite(mes[:, 0]).sum()))
    # courbe de réponse sur les gris : valeur Kinect selon le gris affiché, par canal
    g = vrai[:9, 0]; reponse = mes[:9]
    # linéarisation : interpolation inverse (valeur Kinect → gris équivalent), monotone
    def lineariser(v):
        out = np.empty_like(v)
        for c in range(3):
            r = np.maximum.accumulate(reponse[:, c] + np.arange(9) * 1e-3)
            out[..., c] = np.interp(v[..., c], r, g)
        return out
    sat = (mes.max(1) > 248) | (mes.min(1) > 245)                    # pastille saturée : inutilisable
    sat[0] = False
    print("pastilles saturées :", [SEQ[k] for k in np.flatnonzero(sat)])
    eq = lineariser(mes)                                            # gris équivalents (0..255, sRGB)
    L_mes, L_vrai = srgb_lin(eq), srgb_lin(vrai)
    ok = ~sat & np.isfinite(L_mes).all(1)
    M, *_ = np.linalg.lstsq(L_mes[ok], L_vrai[ok], rcond=None)              # L_vrai ≈ L_mes · M
    corr = np.clip(L_mes @ M, 0, 1)
    corr8 = np.where(corr <= 0.0031308, corr * 12.92, 1.055 * corr ** (1 / 2.4) - 0.055) * 255
    dE_brut = np.linalg.norm(lab(mes) - lab(vrai), axis=1); dE_lin = np.linalg.norm(lab(eq) - lab(vrai), axis=1)
    dE_cor = np.linalg.norm(lab(corr8) - lab(vrai), axis=1)
    # validation croisée : matrice apprise sans la couleur testée
    dE_cv = []
    for k in range(9, len(SEQ)):
        if sat[k]: continue
        sel = (np.arange(len(SEQ)) != k) & ok
        Mk, *_ = np.linalg.lstsq(L_mes[sel], L_vrai[sel], rcond=None)
        ck = np.clip(L_mes[k] @ Mk, 0, 1); ck8 = np.where(ck <= 0.0031308, ck * 12.92, 1.055 * ck ** (1 / 2.4) - 0.055) * 255
        dE_cv.append(float(np.linalg.norm(lab(ck8) - lab(vrai[k]))))
    res = {"zone": zone, "reponse_gris": {"gris_affiche": g.tolist(), "kinect_rvb": np.round(reponse, 1).tolist()},
           "matrice_lineaire": np.round(M, 4).tolist(),
           "deltaE_median": {"brut": round(float(np.median(dE_brut[ok])), 1), "apres_courbe": round(float(np.median(dE_lin[ok])), 1),
                             "apres_courbe_et_matrice": round(float(np.median(dE_cor[ok])), 1),
                             "validation_croisee_couleurs": round(float(np.median(dE_cv)), 1)},
           "par_couleur": [{"affiche": list(map(int, v)), "kinect": np.round(m_, 0).tolist(), "corrige": np.round(c_, 0).tolist(),
                            "dE_brut": round(float(a_), 1), "dE_corrige": round(float(b_), 1), "sature": bool(s_)}
                           for v, m_, c_, a_, b_, s_ in zip(vrai, mes, corr8, dE_brut, dE_cor, sat)]}
    print(json.dumps({k: res[k] for k in ("reponse_gris", "matrice_lineaire", "deltaE_median")}, ensure_ascii=False, indent=1))
    json.dump(res, open(os.path.join(d, "couleurs.json"), "w"), ensure_ascii=False, indent=1)
    # planche : 3 rangées de pastilles
    P = 48; img = np.zeros((3 * P, len(SEQ) * P, 3), np.uint8)
    for k in range(len(SEQ)):
        for r, src in enumerate((vrai, mes, corr8)):
            img[r * P:(r + 1) * P, k * P:(k + 1) * P] = np.clip(np.nan_to_num(src[k]), 0, 255)
    Image.fromarray(img).save(os.path.join(d, "couleurs.png"))


if __name__ == "__main__":
    main()
