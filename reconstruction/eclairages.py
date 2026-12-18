"""Couleur de la pièce selon l'éclairage (bandes LED, plafonnier), demande de l'auteur.

Kinect fixe ; on change les lumières par Home Assistant (eclairages.json : heure de chaque changement). On lit la
couleur moyenne : (1) de l'écran du portable en gris fixe : il émet sa propre lumière, donc ce qui change sur lui vient
de la caméra (exposition et balance des blancs automatiques) ; (2) du mur blanc nu ; (3) du plafond.
Pour chaque éclairage : couleur du mur, gains de balance des blancs qui le rendraient gris neutre, et part de la
réaction de la caméra (écran) dans le changement vu sur le mur.

    python eclairages.py /scans/<dossier>
"""
import glob, json, os, sys
import numpy as np
from PIL import Image

ZONES = {"ecran": (205, 350, 265, 410), "mur": (440, 260, 620, 330), "plafond": (450, 20, 620, 60)}


def sec(h):
    hh, mm, ss = h.split(":"); return int(hh) * 3600 + int(mm) * 60 + float(ss)


def main():
    d = sys.argv[1].rstrip("/")
    E = json.load(open(os.path.join(d, "eclairages.json"), encoding="utf-8"))
    couls = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=","); t = a[:len(couls), 1] - a[0, 1]
    t0 = sec(E["debut_enregistrement"])
    res = []; vignettes = []
    for k, (h, nom) in enumerate(E["etapes"]):
        s = sec(h) - t0
        fin = (sec(E["etapes"][k + 1][0]) - t0) if k + 1 < len(E["etapes"]) else t[-1]
        idx = np.flatnonzero((t > s + 2.0) & (t < fin - 0.5))
        if len(idx) < 10: continue
        idx = idx[:: max(1, len(idx) // 40)]
        ims = np.stack([np.asarray(Image.open(couls[i]).convert("RGB")).astype(float) for i in idx])
        moy = ims.mean(0)
        z = {n: moy[y0:y1, x0:x1].reshape(-1, 3).mean(0) for n, (x0, y0, x1, y1) in ZONES.items()}
        mur = z["mur"]; gains = mur.mean() / np.maximum(mur, 1)
        # écart de la caméra : couleur de l'écran rapportée à sa valeur de la 1re étape
        res.append({"eclairage": nom, "mur_rvb": np.round(mur).tolist(), "plafond_rvb": np.round(z["plafond"]).tolist(),
                    "ecran_rvb": np.round(z["ecran"]).tolist(), "gains_balance_des_blancs_rvb": np.round(gains, 2).tolist(),
                    "teinte_mur": "neutre" if np.ptp(mur) < 0.1 * mur.mean() else ["rouge", "vert", "bleu"][int(np.argmax(mur))] + " dominant"})
        vignettes.append(np.asarray(Image.fromarray(moy.astype(np.uint8)).resize((160, 120))))
    ref = np.array(res[0]["ecran_rvb"], float)
    for r in res:
        e = np.array(r["ecran_rvb"], float); r["camera_reagit_pct"] = round(float(100 * np.abs(e - ref).max() / max(ref.max(), 1)), 1)
    for r in res: print("%-55s mur %-16s écran %-16s gains %s  caméra %+.0f%%" % (r["eclairage"][:55], r["mur_rvb"], r["ecran_rvb"], r["gains_balance_des_blancs_rvb"], r["camera_reagit_pct"]))
    json.dump(res, open(os.path.join(d, "eclairages-resultats.json"), "w"), ensure_ascii=False, indent=1)
    n = len(vignettes); cols = 6; rows = (n + cols - 1) // cols
    planche = np.zeros((rows * 120, cols * 160, 3), np.uint8)
    for i, v in enumerate(vignettes): planche[(i // cols) * 120:(i // cols + 1) * 120, (i % cols) * 160:(i % cols + 1) * 160] = v
    Image.fromarray(planche).save(os.path.join(d, "eclairages.png"))


if __name__ == "__main__":
    main()
