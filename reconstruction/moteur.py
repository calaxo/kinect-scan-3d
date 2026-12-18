"""Caractérise le moteur d'inclinaison de la Kinect à partir d'un balayage (balayage.json : consignes et heures ;
accel.csv : angle réellement atteint, mesuré par l'accéléromètre).

    python moteur.py /scans/<dossier_balayage>

Mesures : correspondance consigne → angle atteint (pente, décalage), retard de réponse, vitesse maximale, et jeu
(hystérésis) : à consigne égale, écart entre l'angle atteint en montant et en descendant, sur les paliers stabilisés.
Écrit moteur.json.
"""
import json, os, sys
import numpy as np


def main():
    d = sys.argv[1].rstrip("/")
    b = json.load(open(os.path.join(d, "balayage.json"), encoding="utf-8"))
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    t = a[:, 1] - a[:, 5] / 1000.0; t = t - a[0, 1]                       # heure de la mesure, depuis la 1re image
    g = np.stack([-a[:, 2], -a[:, 3], a[:, 4]], 1); g /= np.linalg.norm(g, axis=1, keepdims=True)
    ang = np.degrees(np.unwrap(np.arctan2(g[:, 2], g[:, 1])))
    ordre = np.argsort(t); t, ang = t[ordre], ang[ordre]
    # angle « vrai » au repos de la Kinect : on ramène la mesure à l'échelle des consignes par la meilleure droite sur les paliers
    c = np.array(b["consignes"]); tc, cons = c[:, 0], c[:, 1]       # balayage.json compte depuis le début de l'enregistrement (≈ 1re image)
    # consigne en vigueur à chaque instant
    idx = np.searchsorted(tc, t, side="right") - 1
    ok = idx >= 0
    cons_t = np.where(ok, cons[np.clip(idx, 0, None)], np.nan)
    # retard : décalage qui aligne le mieux l'angle mesuré sur la consigne (corrélation)
    meilleurs = []
    for lag in np.arange(0, 3.0, 0.02):
        idx2 = np.searchsorted(tc, t - lag, side="right") - 1
        m = idx2 >= 0
        cc = np.corrcoef(cons[idx2[m]], ang[m])[0, 1]
        meilleurs.append((abs(cc), lag))
    cc, retard = max(meilleurs)
    idx2 = np.searchsorted(tc, t - retard, side="right") - 1; m = idx2 >= 0
    x = cons[idx2[m]]; y = ang[m]
    pente, decal = np.polyfit(x, y, 1)
    yr = (y - decal) / pente                                              # angle atteint, à l'échelle des consignes
    # sens du mouvement : montée ou descente (signe de la consigne qui change)
    sens = np.sign(np.gradient(np.convolve(x, np.ones(15) / 15, mode="same")))
    jeu = []
    for v in np.unique(cons):
        mo = (x == v) & (sens > 0); de = (x == v) & (sens < 0)
        if mo.sum() > 3 and de.sum() > 3:
            jeu.append([float(v), round(float(np.median(yr[mo]) - np.median(yr[de])), 2)])
    grille = np.arange(t[0], t[-1], 0.1); ag = np.interp(grille, t, ang)          # grille régulière 10 Hz (horodatages accel en doublon)
    vit = np.abs(np.diff(np.convolve(ag, np.ones(3) / 3, mode="valid"))) / 0.1
    res = {"retard_s": round(float(retard), 2), "correlation": round(float(cc), 4), "pente_mesure_sur_consigne": round(float(pente), 4),
           "decalage_deg": round(float(decal), 2), "vitesse_max_deg_s": round(float(np.percentile(vit, 99)), 1),
           "ecart_type_suivi_deg": round(float(np.std(yr - x)), 2), "jeu_montee_moins_descente_deg": jeu,
           "jeu_median_deg": round(float(np.median([j[1] for j in jeu])), 2) if jeu else None}
    json.dump(res, open(os.path.join(d, "moteur.json"), "w"), ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
