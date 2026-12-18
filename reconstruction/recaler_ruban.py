"""Recale la trajectoire d'un scan sur le ruban de LED rouge/vert : chaque jonction de segments du ruban est un repère dont
on connaît le numéro ; toutes les images qui la voient doivent la placer au même endroit.

    python recaler_ruban.py /scans/<dossier> [--base geom-edite] [--nom ruban] [--pas 1]

1. Chaque position (une sur --pas) dont l'image lit le ruban (lire_ruban.lire) donne des observations : (numéro de jonction,
   point 3D dans le repère caméra), ramenées dans le monde avec la pose actuelle.
2. Inconnues : un décalage (translation) par image décodée, et la vraie place de chaque jonction. Moindres carrés :
     - chaque observation, une fois décalée, doit tomber sur sa jonction (écart attendu 5 cm) ;
     - deux images décodées voisines ont presque le même décalage (le suivi est bon à court terme ; l'écart permis grandit
       avec le temps qui les sépare) ;
     - le décalage reste raisonnable (1 m d'écart attendu), et celui de la première image décodée est nul (référence).
   Les trois axes se résolvent séparément (translation seule : l'orientation vient déjà du redressement par les murs).
   Deux passes de plus en retirant les observations à plus de 20 cm de leur jonction.
3. Le décalage de chaque position est interpolé entre les images décodées. On écrit trajectoire-<nom>.json, etats, images,
   progression, edition-<nom>.json ([]), recalage-<nom>.json (bilan). Ensuite : refondre.py --nom <nom>.
"""
import json, os, sys, time
from multiprocessing import Pool
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lire_ruban as LR


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


INTR = None
RACINE = None


def _init(intr, racine):
    global INTR, RACINE
    INTR, RACINE = intr, racine


def _lit(tache):
    i, dossier, num = tache
    bgr = cv2.imread(os.path.join(RACINE, dossier, "color", "%06d.jpg" % num))
    p = cv2.imread(os.path.join(RACINE, dossier, "depth", "%06d.png" % num), cv2.IMREAD_UNCHANGED)
    if bgr is None or p is None:
        return i, None
    r = LR.lire(bgr, p, INTR, np.random.default_rng(num))
    if r["etape"] != "decodee":
        return i, None
    return i, [(int(b), [float(x) for x in q]) for b, q in r["bornes"]]


def main():
    d = sys.argv[1].rstrip("/")
    base, nom, pas = arg("--base", "geom-edite"), arg("--nom", "ruban"), arg("--pas", 1, int)
    sb = "" if base == "scan" else "-" + base
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + sb + ".json")))]
    etats = json.load(open(os.path.join(d, "etats" + sb + ".json")))
    origine = json.load(open(os.path.join(d, "images" + sb + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + sb + ".json"), encoding="utf-8"))
    n = min(len(poses), len(etats), len(origine))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    intr = (K[0], K[4], K[6], K[7])
    t0 = time.time()

    taches = [(i, origine[i][0], origine[i][1]) for i in range(0, n, pas) if etats[i] > 0]
    obs = {}
    with Pool(max(1, (os.cpu_count() or 4) - 2), initializer=_init, initargs=(intr, os.path.dirname(d))) as pool:
        for k, (i, o) in enumerate(pool.imap_unordered(_lit, taches, chunksize=16)):
            if o:
                obs[i] = o
            if k % 1000 == 0:
                print("lecture :", k, "/", len(taches), "| décodées", len(obs), "|", round(time.time() - t0), "s", flush=True)
    cles = sorted(obs)
    if len(cles) < 10:
        raise SystemExit("trop peu d'images décodées (%d)" % len(cles))
    print("décodées :", len(cles), "positions sur", len(taches), "|", round(time.time() - t0), "s", flush=True)

    # observations dans le monde (pose actuelle)
    O = []                                            # (indice de clé j, jonction, point monde)
    for j, i in enumerate(cles):
        R, T = poses[i][:3, :3], poses[i][:3, 3]
        for b, q in obs[i]:
            O.append((j, b, R @ np.array(q) + T))
    jonctions = sorted({b for _, b, _ in O}); idx_b = {b: k for k, b in enumerate(jonctions)}
    J, NB = len(cles), len(jonctions)

    def dispersion(dec):
        """écart médian de chaque observation à la place moyenne de sa jonction (m)"""
        pts = {}
        for (j, b, w), g in zip(O, garde):
            if g:
                pts.setdefault(b, []).append(w + dec[j])
        e = [np.linalg.norm(p - np.mean(v, 0)) for v in pts.values() if len(v) > 1 for p in v]
        return float(np.median(e)) if e else 0.0

    garde = np.ones(len(O), bool)
    zero = np.zeros((J, 3))
    avant = dispersion(zero)
    so, sp = 0.05, 1.0
    for passe in range(3):
        rows, cols, vals, rhs = [], [], [], {0: [], 1: [], 2: []}
        r = 0
        for (j, b, w), g in zip(O, garde):           # t_j − X_b = −w
            if not g:
                continue
            rows += [r, r]; cols += [j, J + idx_b[b]]; vals += [1 / so, -1 / so]
            for a in range(3):
                rhs[a].append(-w[a] / so)
            r += 1
        for j in range(J - 1):                       # t_{j+1} − t_j = 0, écart permis selon le temps écoulé
            gap = cles[j + 1] - cles[j]
            s = 0.01 + 0.004 * np.sqrt(gap)
            rows += [r, r]; cols += [j + 1, j]; vals += [1 / s, -1 / s]
            for a in range(3):
                rhs[a].append(0.0)
            r += 1
        for j in range(J):                           # décalage raisonnable ; le premier nul
            rows.append(r); cols.append(j); vals.append(1 / (0.001 if j == 0 else sp))
            for a in range(3):
                rhs[a].append(0.0)
            r += 1
        A = coo_matrix((vals, (rows, cols)), shape=(r, J + NB)).tocsr()
        sol = np.stack([lsqr(A, np.array(rhs[a]), atol=1e-10, btol=1e-10, iter_lim=20000)[0] for a in range(3)], 1)
        dec, X = sol[:J], sol[J:]
        res = np.array([np.linalg.norm(w + dec[j] - X[idx_b[b]]) for j, b, w in O])
        nouveau = res < 0.20
        print("passe %d : observations gardées %d / %d, écart médian %.1f cm" % (passe + 1, garde.sum(), len(O), np.median(res[garde]) * 100), flush=True)
        if (nouveau == garde).all():
            break
        garde = nouveau
    apres = dispersion(dec)
    print("dispersion des jonctions : avant %.1f cm, après %.1f cm" % (avant * 100, apres * 100), flush=True)

    # interpolation du décalage à toutes les positions
    c = np.array(cles)
    T_all = np.stack([np.interp(np.arange(n), c, dec[:, a]) for a in range(3)], 1)
    nouvelles = []
    for i in range(n):
        P = poses[i].copy(); P[:3, 3] += T_all[i]; nouvelles.append(P)
    norme = np.linalg.norm(dec, axis=1)
    sn = "-" + nom
    json.dump([p.tolist() for p in nouvelles], open(os.path.join(d, "trajectoire" + sn + ".json"), "w"))
    json.dump(etats[:n], open(os.path.join(d, "etats" + sn + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images" + sn + ".json"), "w"))
    p2 = dict(prog); p2["corrige_par"] = "recaler_ruban.py (jonctions du ruban rouge/vert), base " + base
    open(os.path.join(d, "progression" + sn + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    f_ed = os.path.join(d, "edition" + sn + ".json")
    if not os.path.exists(f_ed):
        open(f_ed, "w", encoding="utf-8").write("[]")
    bilan = {"base": base, "positions_lues": len(taches), "positions_decodees": J, "jonctions_vues": NB, "observations": len(O),
             "observations_gardees": int(garde.sum()), "dispersion_avant_cm": round(avant * 100, 1), "dispersion_apres_cm": round(apres * 100, 1),
             "decalage_median_cm": round(float(np.median(norme)) * 100, 1), "decalage_max_cm": round(float(norme.max()) * 100, 1),
             "duree_s": round(time.time() - t0, 1)}
    json.dump(bilan, open(os.path.join(d, "recalage" + sn + ".json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
