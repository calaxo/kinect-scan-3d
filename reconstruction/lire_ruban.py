"""Lit le motif rouge/vert du ruban de LED dans les images d'un scan (le « QR code » du plafond). Étape de test : on mesure
combien d'images arrivent à dire quel morceau du ruban elles voient, sans encore toucher au calcul de la trajectoire.

    python lire_ruban.py /scans/<dossier> [--pas 10] [--debug 12]

Pour chaque image (une sur --pas) :
  1. pixels du ruban : rouge ou vert très saturés et lumineux, avec une profondeur valable -> points 3D (repère caméra) ;
  2. la ligne du ruban : droite 3D trouvée par tirage (RANSAC), points à moins de 6 cm gardés ;
  3. on range les points le long de la droite (coordonnée s, en mètres), on fait des cases de 1 cm (rouge, vert, rien),
     puis des plages de même couleur ; longueur d'une plage / 0,333 m = nombre de segments ;
  4. les plages du bout sont coupées par le bord de l'image : on ne sait que « au moins n segments » ;
  5. on cherche la suite dans le motif, à l'endroit et à l'envers. Une seule place possible : l'image est décodée.
Écrit lecture-ruban.json (bilan + une ligne par image décodée) et, avec --debug, des images annotées dans ruban-debug\.
"""
import glob, json, os, sys, time
import cv2
import numpy as np


def arg(nom, defaut, typ=int):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


ICI = os.path.dirname(os.path.abspath(__file__))
M = json.loads(open(os.path.join(ICI, "motif-ruban-haut.json"), "rb").read().decode("utf-8", "replace"))  # fichier écrit en cp1252
MOTIF, PAS_M = M["motif"], float(M["pas_m"])


def masques(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    vif = (s > 50) & (v > 110)
    return vif & ((h < 12) | (h > 160)), vif & (h > 38) & (h < 100)


def droite(P, rng, seuil=0.06, essais=150):
    """Meilleure droite 3D (point, direction) par tirage ; rend aussi le masque des points proches."""
    best, bm = None, None
    for _ in range(essais):
        i, j = rng.choice(len(P), 2, replace=False)
        d = P[j] - P[i]; L = np.linalg.norm(d)
        if L < 0.3:
            continue
        d /= L
        r = P - P[i]; dist = np.linalg.norm(r - np.outer(r @ d, d), axis=1)
        m = dist < seuil
        if bm is None or m.sum() > bm.sum():
            best, bm = (P[i], d), m
    if best is None:
        return None, None
    # affinage : axe principal des points retenus
    Q = P[bm]; c = Q.mean(0); _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
    d = Vt[0]; r = P - c; m = np.linalg.norm(r - np.outer(r @ d, d), axis=1) < seuil
    return (c, d), m


def plages(s, lab, case=0.01):
    """Plages de même couleur le long de s : liste de [couleur 'R'/'V', début, fin] (m). Les trous de moins de 4 cm sont bouchés."""
    lo, hi = s.min(), s.max()
    nb = int((hi - lo) / case) + 1
    cr, cv = np.zeros(nb), np.zeros(nb)
    k = ((s - lo) / case).astype(int)
    np.add.at(cr, k[lab == 0], 1); np.add.at(cv, k[lab == 1], 1)
    c = np.where(cr + cv == 0, -1, np.where(cr >= cv, 0, 1))
    # boucher les petits trous (une case vide prend la couleur de ses voisins s'ils sont d'accord, jusqu'à 4 cases)
    i = 0
    while i < nb:
        if c[i] == -1:
            j = i
            while j < nb and c[j] == -1:
                j += 1
            if 0 < i and j < nb and j - i <= 4 and c[i - 1] == c[j]:
                c[i:j] = c[j]
            i = j
        else:
            i += 1
    res = []
    for i in range(nb):
        if c[i] == -1:
            continue
        if res and res[-1][0] == "RV"[c[i]] and abs(res[-1][2] - (lo + i * case)) < case * 1.5:
            res[-1][2] = lo + (i + 1) * case
        else:
            res.append(["RV"[c[i]], lo + i * case, lo + (i + 1) * case])
    # plages trop courtes (< 1/3 de segment) : bruit, on les retire puis on recolle
    res = [r for r in res if r[2] - r[1] > PAS_M / 3]
    out = []
    for r in res:
        if out and out[-1][0] == r[0] and r[1] - out[-1][2] < PAS_M / 2:
            out[-1][2] = r[2]
        else:
            out.append(list(r))
    return out


def chercher(runs):
    """runs : liste de (couleur, longueur mesurée en segments (à virgule), exact). Compare à chaque place possible du motif,
    à l'endroit et à l'envers, en tolérant les erreurs de longueur : coût = somme des écarts des plages intérieures, plus ce
    qui dépasse pour les plages du bout (coupées : elles peuvent être plus courtes que la vraie, pas plus longues).
    Rend [(coût, segment de départ, sens)] trié."""
    res = []
    for sens, mot in ((1, MOTIF), (-1, MOTIF[::-1])):
        rl, i = [], 0                                   # le motif en plages : (couleur, début, longueur)
        while i < len(mot):
            j = i
            while j < len(mot) and mot[j] == mot[i]:
                j += 1
            rl.append((mot[i], i, j - i)); i = j
        for r0 in range(len(rl) - len(runs) + 1):
            if rl[r0][0] != runs[0][0]:
                continue
            cout = 0.0
            for (col, nf, exact), (_, _, long) in zip(runs, rl[r0:r0 + len(runs)]):
                cout += abs(nf - long) if exact else max(0.0, nf - long - 0.25)
            # morceau lu : des plages intérieures (sûres) ; repéré par son milieu dans le motif d'origine, qui ne dépend pas du sens
            dedans = rl[r0 + 1:r0 + len(runs) - 1] or rl[r0:r0 + len(runs)]
            a, b = dedans[0][1], dedans[-1][1] + dedans[-1][2] - 1
            if sens == -1:
                a, b = len(mot) - 1 - b, len(mot) - 1 - a
            # bornes : chaque changement de couleur lu (entre la plage k et k+1) est une jonction de segments dont on connaît le
            # numéro dans le motif d'origine : numéro du segment qui la suit, dans l'ordre d'origine
            bornes = [rl[r0 + k + 1][1] if sens == 1 else len(mot) - rl[r0 + k + 1][1] for k in range(len(runs) - 1)]
            res.append((cout, round((a + b) / 2, 1), sens, bornes))
    return sorted(res)


def lire(bgr, p, intr, rng):
    """Lit le ruban dans une image. Rend un dict : etape ∈ {rien, ligne, court, ambigu, impossible, decodee}, et pour une image
    décodée : milieu (segment), sens, cout, bornes = [(numéro de jonction, point 3D dans le repère caméra)], suite, distance."""
    fx, fy, cx, cy = intr
    out = {"etape": "rien"}
    mr, mv = masques(bgr)
    ok = (p > 400) & (p < 6000)
    vr, ur = np.nonzero(mr & ok); vg, ug = np.nonzero(mv & ok)
    if len(vr) + len(vg) < 150:
        return out
    vv, uu = np.concatenate([vr, vg]), np.concatenate([ur, ug])
    if len(vv) > 6000:
        k = rng.choice(len(vv), 6000, replace=False); vv, uu = vv[k], uu[k]
    z = p[vv, uu] / 1000.0
    P = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], 1)
    L, m = droite(P, rng)
    if L is None or m.sum() < 100:
        return out
    c, dvec = L; s0 = (P[m] - c) @ dvec
    if s0.max() - s0.min() < PAS_M * 2:
        return out
    out["etape"] = "ligne"
    # lecture le long de la droite, dans l'image : la profondeur ne sert qu'à placer la droite (l'échelle) ; chaque point
    # de la droite, tous les centimètres, est projeté dans l'image et prend la couleur dominante d'une petite bande autour
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vvv = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    rouge = (ss > 50) & (vvv > 110) & ((hh < 12) | (hh > 160))
    vert = (ss > 40) & (vvv > 110) & (hh > 38) & (hh < 100)
    ts = np.arange(s0.min() - 0.4, s0.max() + 0.4, 0.01)       # pas au-delà de ce que la profondeur voit (sinon on passe l'angle de la pièce)
    Q = c + np.outer(ts, dvec)
    devant = Q[:, 2] > 0.3
    u = np.where(devant, Q[:, 0] / np.maximum(Q[:, 2], 1e-6) * fx + cx, -1); v = np.where(devant, Q[:, 1] / np.maximum(Q[:, 2], 1e-6) * fy + cy, -1)
    dedans = devant & (u >= 4) & (u < 636) & (v >= 4) & (v < 476)
    s, labs = [], []
    for t, uu_, vv_ in zip(ts[dedans], u[dedans].astype(int), v[dedans].astype(int)):
        br, bv = rouge[vv_ - 4:vv_ + 5, uu_ - 2:uu_ + 3].sum(), vert[vv_ - 4:vv_ + 5, uu_ - 2:uu_ + 3].sum()
        if br + bv >= 4:
            s.append(t); labs.append(0 if br >= bv else 1)
    if len(s) < 20:
        return out
    s, labs = np.array(s), np.array(labs)
    R = plages(s, labs)
    if len(R) < 2:
        return out
    runs = [(col, (b - a) / PAS_M, 0 < k < len(R) - 1) for k, (col, a, b) in enumerate(R)]
    out.update(runs=runs, s=s, labs=labs, c=c, dvec=dvec)
    if sum(max(1, round(n)) for _, n, _ in runs) < 7:
        out["etape"] = "court"; return out
    cand = chercher(runs)
    out["suite"] = "".join(col * max(1, round(n)) for col, n, _ in runs)
    if cand and cand[0][0] < 0.8 and (len(cand) < 2 or cand[1][0] >= cand[0][0] + 0.6):
        cout, milieu, sens, bornes = cand[0]
        pts = [c + dvec * (R[k][2] + R[k + 1][1]) / 2 for k in range(len(R) - 1)]
        out.update(etape="decodee", milieu=milieu, sens=sens, cout=round(cout, 2), second=round(cand[1][0], 2) if len(cand) > 1 else None,
                   bornes=list(zip(bornes, pts)), longueur_m=round(float(s.max() - s.min()), 2), distance_m=round(float(np.median(P[m][:, 2])), 2))
    else:
        out["etape"] = "ambigu" if cand and cand[0][0] < 0.8 else "impossible"
    return out


def main():
    d = sys.argv[1].rstrip("/")
    pas, ndebug = arg("--pas", 10), arg("--debug", 0)
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    intr = (K[0], K[4], K[6], K[7]); fx, fy, cx, cy = intr
    couleurs = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    rng = np.random.default_rng(0)
    rep_debug = os.path.join(d, arg("--dossier-debug", "ruban-debug", str))
    if ndebug:
        os.makedirs(rep_debug, exist_ok=True)
    stats = dict(images=0, avec_ruban=0, sept_segments=0, decodees=0, ambigues=0, impossibles=0)
    ecarts, lignes, debug_faits = [], [], 0
    t0 = time.time()
    for f in couleurs[::pas]:
        num = int(os.path.basename(f)[:6]); stats["images"] += 1
        bgr = cv2.imread(f); p = cv2.imread(os.path.join(d, "depth", "%06d.png" % num), cv2.IMREAD_UNCHANGED)
        r = lire(bgr, p, intr, rng)
        if r["etape"] == "rien":
            continue
        stats["avec_ruban"] += 1
        ecarts += [n - round(n) for _, n, ex in r.get("runs", []) if ex]
        if r["etape"] in ("ligne", "court"):
            continue
        stats["sept_segments"] += 1
        if r["etape"] == "decodee":
            stats["decodees"] += 1
            lignes.append({"image": num, "segment": r["milieu"], "sens": r["sens"], "cout": r["cout"], "second": r["second"], "suite": r["suite"],
                           "longueur_m": r["longueur_m"], "distance_m": r["distance_m"]})
        elif r["etape"] == "ambigu":
            stats["ambigues"] += 1
        else:
            stats["impossibles"] += 1
        if debug_faits < ndebug and stats["sept_segments"] % 7 == 1:
            im = bgr.copy()
            for t, l in zip(r["s"], r["labs"]):
                q = r["c"] + t * r["dvec"]
                cv2.circle(im, (int(q[0] / q[2] * fx + cx), int(q[1] / q[2] * fy + cy) + 12), 2, (255, 255, 255) if l == 0 else (255, 0, 255), -1)
            txt = r["suite"] + ("  -> segment %s" % r["milieu"] if r["etape"] == "decodee" else "  -> non lu")
            cv2.putText(im, txt, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imwrite(os.path.join(rep_debug, "%06d.jpg" % num), im); debug_faits += 1
        if stats["images"] % 200 == 0:
            print(stats, round(time.time() - t0), "s", flush=True)
    e = np.abs(np.array(ecarts)) if ecarts else np.zeros(1)
    stats["plages_interieures_mesurees"] = len(ecarts)
    stats["ecart_longueur_mediane_en_segments"] = round(float(np.median(e)), 3)
    stats["plages_a_moins_de_0_2_segment"] = round(float((e < 0.2).mean()), 3)
    # cohérence : deux images décodées à moins de 40 images d'écart doivent voir des morceaux voisins (3 segments au plus)
    ok = ko = 0
    for a, b in zip(lignes, lignes[1:]):
        if b["image"] - a["image"] <= 40:
            if abs(b["segment"] - a["segment"]) <= 3:
                ok += 1
            else:
                ko += 1
    stats["paires_proches_coherentes"], stats["paires_proches_incoherentes"] = ok, ko
    stats["duree_s"] = round(time.time() - t0, 1)
    json.dump({"bilan": stats, "decodees": lignes}, open(os.path.join(d, "lecture-ruban.json"), "w"), ensure_ascii=False)
    print(stats, flush=True)


if __name__ == "__main__":
    main()