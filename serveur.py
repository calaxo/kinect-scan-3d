"""Kinect en direct dans le navigateur : nuage de points 3D + fonctions lisibles par un agent.

    python serveur.py            # puis ouvrir http://127.0.0.1:8765/
    python serveur.py 8800       # autre port

Par défaut le service n'écoute que sur cette machine (127.0.0.1). Avec --reseau, les autres appareils du réseau local peuvent seulement voir, incliner et lancer ou arrêter un enregistrement.
Par défaut la profondeur ET la couleur sont lues ensemble (profondeur alignée sur l'image couleur) :
cela demande un port USB qui suit (port arrière de ce PC : oui ; façade : non).
    python serveur.py --sans-couleur     # profondeur seule, si des images se perdent

Pour un humain : la page / (nuage 3D qui tourne à la souris, couleurs par distance ou par hauteur).
Pour un agent (réponses JSON, sauf mention) :
    /api/scene          résumé : distances, part mesurée, objet le plus proche, grille 3x3, cadence
    /api/proche         l'obstacle le plus proche : distance, position en mètres, où dans l'image
    /api/distance?x=&y= distance au pixel (0..639, 0..479), moyenne sur un petit carré
    /api/reference      mémorise la scène actuelle comme référence (pièce « vide »)
    /api/mouvement      ce qui a changé depuis la référence : part de l'image, position, taille
    /api/dessus.png     vue de dessus de la pièce (image) ; /api/profondeur.png : l'image de profondeur
    /api/couleur.png    l'image de la caméra couleur (si le service tourne avec la couleur)
    /api/accel          accéléromètre (où est le bas) ; enregistré à chaque image d'un scan dans accel.csv
    /api/incliner?deg=  incline la Kinect (-27..27) ; /api/led?c=vert|rouge|orange|clignote|off
    /api/enregistrer?on=1|0  démarre ou arrête l'enregistrement d'un scan (dossier scans/<date>/color et depth)
    /api/reconstruire   reconstruit le dernier scan sur la carte graphique (?dossier=, ?pas=2 pour une image sur deux, ?voxel=0.01)
    /api/reconstruction avancement : image en cours, cadence, recalages ratés, position de la caméra, étendue du modèle
    /rejeu?dossier=&nom=  le rejeu-éditeur d'un scan (clic = instant d'un point, Alt + glisser = sélection, déplacer, écarter, recalculer)
    /direct             page 3D de la reconstruction en cours : modèle, caméra, décisions (/direct.json, /direct.bin)
    /api/scans          liste des scans et de leur état ; /scan.bin : le nuage reconstruit, au format de la page
    /statique           scan « statique » : Kinect fixe, la personne tourne sur elle-même ; réglage de la boîte, aperçu, enregistrement
    /api/boite?xmin=&xmax=&ymin=&ymax=&zmin=&zmax=  lit ou règle la boîte du mode statique (mètres, x droite, y haut, z devant)
    /api/apercu.png     image couleur où seul ce qui est dans la boîte reste éclairé
    /api/aide           cette liste
    /api/arret          arrête proprement (à préférer à un arrêt brutal, qui peut bloquer la caméra)
"""
import ctypes, io, json, os, queue, struct, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import kinect as K

FX, FY, CX, CY = 594.21, 591.04, 339.5, 242.7      # optique de la caméra de profondeur (valeurs d'OpenKinect)
FXC, FYC, CXC, CYC = 525.0, 525.0, 319.5, 239.5     # optique de la caméra couleur, pour la profondeur alignée dessus
DEPTH_REGISTERED = 4                                # profondeur en millimètres, alignée sur l'image couleur
DIRECT = "--sans-direct" not in sys.argv            # reconstruction en direct lancée à chaque enregistrement
RESEAU = "--reseau" in sys.argv                    # écoute aussi le réseau local (téléphone), en accès restreint
# ce qu'un autre appareil du réseau a le droit d'appeler : voir, et démarrer ou arrêter un enregistrement. Rien d'autre.
OUVERT_AU_RESEAU = {"/", "/direct", "/direct.bin", "/direct.json", "/scan.bin", "/nuage.bin", "/api/scene", "/api/enregistrer",
                    "/api/reconstruction", "/api/scans", "/api/aide", "/statique", "/api/boite", "/api/apercu.png", "/boite.bin", "/api/incliner", "/api/fond"}   # incliner : réglé par l'auteur depuis la page de capture (mode personne)
COULEUR = "--sans-couleur" not in sys.argv           # couleur + profondeur ensemble : demande un bon port USB
LARG, HAUT, PAS = 640, 480, 2                       # PAS : un point sur deux dans chaque sens pour le nuage


class Etat:
    def __init__(self):
        self.verrou = threading.Lock()
        self.brut = None            # dernière image de profondeur (uint16 : brute, ou millimètres si alignée)
        self.rvb = None             # dernière image couleur (480 x 640 x 3), si COULEUR
        self.n = 0                  # images reçues
        self.t0 = time.time()
        self.cadence = 0.0
        self.reference = None       # profondeur de référence, en mètres
        self.ref_date = None
        self.angle = 0.0            # inclinaison lue, en degrés
        self.actif = True
        self.erreur = None
        # enregistrement d'un scan : images couleur + profondeur alignée, écrites par un fil à part
        self.enr = {"actif": False, "dossier": None, "images": 0, "perdues": 0, "debut": None, "vitesse_pct": 0.0}
        self.file = queue.Queue(maxsize=150)
        # mode statique : boîte de ce qu'on garde (repère redressé : x droite, y haut, z devant, en mètres)
        self.boite = {"xmin": -0.7, "xmax": 0.7, "ymin": -1.2, "ymax": 1.2, "zmin": 0.8, "zmax": 2.2}
        self.fond = None            # mode statique : profondeur du décor vide (mm, médiane de plusieurs images), idée de l'auteur
        self.fond_date = None


E = Etat()
_uu, _vv = np.meshgrid(np.arange(LARG), np.arange(HAUT))


def boucle_capture():
    n0, t0 = 0, time.time()
    while E.actif:
        try:
            if COULEUR:
                d = K._prise(K.lib.freenect_sync_get_depth, DEPTH_REGISTERED, (HAUT, LARG), np.uint16)
                v = K._prise(K.lib.freenect_sync_get_video, K.VIDEO_RGB, (HAUT, LARG, 3), np.uint8)
            else:
                d = K._prise(K.lib.freenect_sync_get_depth, K.DEPTH_11BIT, (HAUT, LARG), np.uint16)
                v = None
        except Exception as e:
            E.erreur = str(e)
            time.sleep(1)
            continue
        with E.verrou:
            avant = E.brut
            E.brut, E.rvb, E.n, E.erreur = d, v, E.n + 1, None
        if E.enr["actif"] and v is not None:
            # part de l'image dont la distance a changé de plus de 10 cm depuis l'image d'avant : indice de vitesse du geste
            E.enr["mesure_pct"] = 100.0 * float((d[::8, ::8] > 0).mean())
            if avant is not None:
                a, b = avant[::8, ::8].astype(np.int32), d[::8, ::8].astype(np.int32)
                deux = (a > 0) & (b > 0)
                if deux.any():
                    E.enr["vitesse_pct"] = 0.8 * E.enr["vitesse_pct"] + 0.2 * 100.0 * float((np.abs(a - b)[deux] > 100).mean())
            try:
                E.file.put_nowait((E.enr["images"] + E.enr["perdues"], d, v, getattr(E, "accel", None), time.time()))
                E.enr["images"] += 1
            except queue.Full:
                E.enr["perdues"] += 1
        if time.time() - t0 >= 2:
            E.cadence = (E.n - n0) / (time.time() - t0)
            n0, t0 = E.n, time.time()
    K.arret()


def boucle_ecriture():
    """Écrit les images du scan sur le disque sans ralentir la capture."""
    from PIL import Image
    while E.actif or not E.file.empty():
        try:
            i, d, v, acc, t_img = E.file.get(timeout=0.5)
        except queue.Empty:
            continue
        dossier = E.enr["dossier"]
        try:
            Image.fromarray(v).save(os.path.join(dossier, "color", "%06d.jpg" % i), quality=92)
            Image.fromarray(d).save(os.path.join(dossier, "depth", "%06d.png" % i), compress_level=1)
            if acc:
                # une ligne par image : numéro, heure, accélération x y z (819 = 1 g), âge de la mesure en millisecondes
                with open(os.path.join(dossier, "accel.csv"), "a") as fa:
                    fa.write("%d,%.3f,%d,%d,%d,%d\n" % (i, t_img, acc[0], acc[1], acc[2], round((t_img - acc[3]) * 1000)))
        except Exception as e:
            E.erreur = "écriture : %s" % e


def enregistrement(on, mode=None):
    if on and not E.enr["actif"]:
        if not COULEUR:
            return {"erreur": "le service doit tourner avec la couleur pour enregistrer un scan"}
        statique = mode == "statique"
        balayage = mode == "balayage"      # Kinect fixe sur son pied, seul le moteur la fait pencher : pas de calcul automatique
        dossier = os.path.join(K.ICI, "scans", time.strftime("%Y-%m-%d_%Hh%Mm%S") + ("_statique" if statique else "_balayage" if balayage else ""))
        os.makedirs(os.path.join(dossier, "color")); os.makedirs(os.path.join(dossier, "depth"))
        with open(os.path.join(dossier, "intrinsic.json"), "w") as f:
            json.dump({"width": LARG, "height": HAUT, "intrinsic_matrix": [FXC, 0, 0, 0, FYC, 0, CXC, CYC, 1]}, f)
        if statique:
            # la boîte et l'inclinaison au moment du départ : le calcul efface de chaque image tout ce qui est hors de la boîte
            with open(os.path.join(dossier, "boite.json"), "w", encoding="utf-8") as f:
                json.dump(dict(E.boite, angle=E.angle, fond=E.fond is not None, fond_date=E.fond_date), f)
            if E.fond is not None:
                from PIL import Image
                Image.fromarray(E.fond).save(os.path.join(dossier, "fond.png"))
        E.enr.update(actif=True, dossier=dossier, images=0, perdues=0, debut=time.time(), vitesse_pct=0.0, mode="statique" if statique else "balayage" if balayage else "piece")
        if DIRECT and not statique and not balayage:
            suivre_en_direct(os.path.basename(dossier))
    elif not on and E.enr["actif"]:
        E.enr["actif"] = False
        E.enr["duree_s"] = round(time.time() - E.enr["debut"], 1)
        threading.Thread(target=poser_fin, args=(E.enr["dossier"], E.enr.get("mode") == "statique"), daemon=True).start()
    return etat_enregistrement()


def poser_fin(dossier, statique=False):
    """Quand toutes les images sont écrites, pose le fichier « fin » : le calcul en direct sait alors qu'il peut conclure.
    En mode statique, lance alors le calcul haute résolution, la page de rejeu et les surfaces en triangles."""
    t = time.time()
    while not E.file.empty() and time.time() - t < 60:
        time.sleep(0.1)
    time.sleep(0.3)
    with open(os.path.join(dossier, "fin"), "w") as f:
        f.write("fin")
    if statique:
        nom = os.path.basename(dossier)
        cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", SCANS + ":/scans", "-v", os.path.join(K.ICI, "reconstruction") + ":/r:ro", "kinect-o3d", "sh", "-c",
               "python /r/statique.py /scans/%s && python /r/rejeu.py /scans/%s --nom statique" % ((nom,) * 2)]   # statique.py fait aussi les surfaces
        journal = open(os.path.join(dossier, "reconstruction.log"), "w")
        subprocess.Popen(cmd, stdout=journal, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def suivre_en_direct(nom):
    """Lance, dans le conteneur « kinect-o3d », le calcul qui suit l'enregistrement en cours (page /direct), puis, une fois
    l'enregistrement fini, le calcul complet sur toutes les images."""
    r = "/r/reconstruire.py /scans/" + nom
    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", os.path.join(K.ICI, "scans") + ":/scans", "-v", os.path.join(K.ICI, "reconstruction") + ":/r:ro",
           "kinect-o3d", "sh", "-c", "python " + r + " --suivre --direct 45 ; python " + r]
    journal = open(os.path.join(K.ICI, "scans", nom, "reconstruction.log"), "w")
    subprocess.Popen(cmd, stdout=journal, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def etat_enregistrement():
    e = dict(E.enr)
    e["en_attente_d_ecriture"] = E.file.qsize()
    if e["actif"]:
        e["duree_s"] = round(time.time() - e["debut"], 1)
        v = e["vitesse_pct"]
        m = e.get("mesure_pct", 100)
        # Trop près d'un objet (moins de 50 cm) ou face à une surface vide, la Kinect ne mesure presque rien :
        # c'est là que le suivi a décroché lors d'un scan d'essai.
        e["alerte"] = m < 50 or v > 30
        e["conseil"] = ("RECULE : trop près ou rien à mesurer" if m < 50 else
                        "trop vite, ralentis" if v > 30 else "un peu vite" if v > 18 else "bonne vitesse")
    e["vitesse_pct"] = round(e["vitesse_pct"], 1)
    e.pop("debut", None)
    return e


SCANS = os.path.join(K.ICI, "scans")


def dernier_scan(nom=None):
    if nom and os.path.isdir(os.path.join(SCANS, os.path.basename(nom))):
        return os.path.basename(nom)
    d = sorted(x for x in os.listdir(SCANS) if os.path.isdir(os.path.join(SCANS, x))) if os.path.isdir(SCANS) else []
    return d[-1] if d else None


def reconstruire(nom, pas=1, voxel=0.01):
    """Lance la reconstruction du scan sur la carte graphique, dans le conteneur Docker « kinect-o3d »."""
    nom = dernier_scan(nom)
    if not nom:
        return {"erreur": "aucun scan enregistré"}
    for f in ("progression.json", "scan.bin"):
        try:
            os.remove(os.path.join(SCANS, nom, f))
        except OSError:
            pass
    cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", SCANS + ":/scans", "-v", os.path.join(K.ICI, "reconstruction") + ":/r:ro",
           "kinect-o3d", "python", "/r/reconstruire.py", "/scans/" + nom, "--pas", str(int(pas)), "--voxel", str(float(voxel))]
    journal = open(os.path.join(SCANS, nom, "reconstruction.log"), "w")
    subprocess.Popen(cmd, stdout=journal, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return {"lance": True, "dossier": nom, "suivi": "/api/reconstruction"}


def etat_reconstruction(nom=None):
    nom = dernier_scan(nom)
    if not nom:
        return {"etat": "aucun scan"}
    f = os.path.join(SCANS, nom, "progression.json")
    if not os.path.exists(f):
        return {"etat": "pas lancée", "dossier": nom, "images": len(os.listdir(os.path.join(SCANS, nom, "color")))}
    try:
        return json.load(open(f, encoding="utf-8"))
    except Exception:
        return {"etat": "en cours", "dossier": nom}


def lire_angle():
    class Tilt(ctypes.Structure):
        _fields_ = [("ax", ctypes.c_int16), ("ay", ctypes.c_int16), ("az", ctypes.c_int16),
                    ("angle", ctypes.c_int8), ("statut", ctypes.c_int)]
    p = ctypes.POINTER(Tilt)()
    try:
        if K.lib.freenect_sync_get_tilt_state(ctypes.byref(p), 0) == 0 and p:
            E.angle = p.contents.angle / 2.0
            # accéléromètre : 819 unités = 1 g. Kinect immobile et droite : environ (0, 819, 0), c'est-à-dire « le bas ».
            E.accel = (p.contents.ax, p.contents.ay, p.contents.az, time.time())
    except Exception:
        pass
    return E.angle


def boucle_accel():
    """Lit l'accéléromètre de la Kinect une quinzaine de fois par seconde, à part, pour ne pas ralentir les images."""
    while E.actif:
        lire_angle()
        time.sleep(0.06)


def metres():
    with E.verrou:
        d = None if E.brut is None else E.brut.copy()
    if d is None:
        return None
    if COULEUR:
        m = d.astype(np.float64) / 1000.0
        m[d == 0] = np.nan
    else:
        m = K.metres(d)
    m[(m < 0.3) | (m > 9.0)] = np.nan
    return m


def points(m, pas=1):
    """Renvoie x (droite), y (haut), z (devant) en mètres, redressés de l'inclinaison de la Kinect."""
    z = m[::pas, ::pas]
    fx, fy, cx, cy = (FXC, FYC, CXC, CYC) if COULEUR else (FX, FY, CX, CY)
    x = (_uu[::pas, ::pas] - cx) * z / fx
    y = -(_vv[::pas, ::pas] - cy) * z / fy
    a = np.radians(E.angle)
    if abs(a) > 1e-3:
        y, z = y * np.cos(a) + z * np.sin(a), -y * np.sin(a) + z * np.cos(a)
    return x, y, z


def hors_fond(m):
    """Pixels plus proches que le décor vide d'au moins 4 cm (ce qui est entré dans la scène) ; tout vrai si pas de fond."""
    if E.fond is None or not COULEUR:
        return np.ones(m.shape, bool)
    f = E.fond.astype(np.float64) / 1000.0
    with np.errstate(invalid="ignore"):
        return (f == 0) | (m < f - 0.04)


def dans_boite(m):
    """Masque des pixels dont le point 3D est dans la boîte du mode statique (et pas dans le décor capturé à vide)."""
    x, y, z = points(m)
    b = E.boite
    with np.errstate(invalid="ignore"):
        g = (x >= b["xmin"]) & (x <= b["xmax"]) & (y >= b["ymin"]) & (y <= b["ymax"]) & (z >= b["zmin"]) & (z <= b["zmax"])
    return g & ~np.isnan(m) & hors_fond(m)


def apercu_boite(m):
    """Image couleur où seul le contenu de la boîte reste éclairé (le reste assombri), avec un liseré vert."""
    with E.verrou:
        v = None if E.rvb is None else E.rvb.copy()
    g = dans_boite(m)
    if v is None:
        v = np.zeros((HAUT, LARG, 3), np.uint8)
    out = (v * 0.25).astype(np.uint8)
    out[g] = v[g]
    bord = g & ~(np.roll(g, 1, 0) & np.roll(g, -1, 0) & np.roll(g, 1, 1) & np.roll(g, -1, 1))
    out[bord] = (60, 255, 90)
    return png(out)


def arrondi(v, n=2):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def zone(u, v):
    return ("haut", "milieu", "bas")[min(int(v * 3 / HAUT), 2)] + " " + ("gauche", "centre", "droite")[min(int(u * 3 / LARG), 2)]


def api_proche(m):
    ok = ~np.isnan(m)
    if not ok.any():
        return {"mesure": False}
    seuil = np.nanpercentile(m, 1.5)
    masque = ok & (m <= seuil + 0.08)
    vs, us = np.nonzero(masque)
    u, v = float(np.median(us)), float(np.median(vs))
    x, y, z = points(m)
    return {"mesure": True, "distance_m": arrondi(np.nanmedian(m[masque])), "pixel": [int(u), int(v)], "ou_dans_l_image": zone(u, v),
            "position_m": {"droite": arrondi(np.nanmedian(x[masque])), "haut": arrondi(np.nanmedian(y[masque])), "devant": arrondi(np.nanmedian(z[masque]))},
            "taille_pixels": int(masque.sum())}


def api_scene(m):
    ok = ~np.isnan(m)
    grille = []
    for j in range(3):
        ligne = []
        for i in range(3):
            c = m[j * HAUT // 3:(j + 1) * HAUT // 3, i * LARG // 3:(i + 1) * LARG // 3]
            ligne.append(arrondi(np.nanmedian(c)) if (~np.isnan(c)).mean() > 0.05 else None)
        grille.append(ligne)
    centre = m[HAUT // 2 - 10:HAUT // 2 + 10, LARG // 2 - 10:LARG // 2 + 10]
    return {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "images_par_seconde": round(E.cadence, 1), "couleur": COULEUR, "images_recues": E.n,
            "part_mesuree_pct": round(100 * float(ok.mean()), 1),
            "distance_m": {"plus_proche": arrondi(np.nanpercentile(m, 1)) if ok.any() else None, "mediane": arrondi(np.nanmedian(m)) if ok.any() else None,
                           "plus_loin": arrondi(np.nanpercentile(m, 99)) if ok.any() else None,
                           "centre": arrondi(np.nanmedian(centre)) if (~np.isnan(centre)).any() else None},
            "grille_3x3_m": {"lecture": "médiane par zone, de haut en bas et de gauche à droite ; null = pas de mesure", "valeurs": grille},
            "objet_le_plus_proche": api_proche(m), "inclinaison_deg": lire_angle(),
            "reference_posee": E.ref_date, "erreur_capture": E.erreur, "enregistrement": etat_enregistrement()}


def api_mouvement(m, seuil=0.12):
    if E.reference is None:
        return {"reference": False, "aide": "appeler d'abord /api/reference, pièce au repos"}
    r = E.reference
    deux = ~np.isnan(m) & ~np.isnan(r)
    diff = np.zeros(m.shape, bool)
    diff[deux] = np.abs(m[deux] - r[deux]) > seuil
    # le bruit de mesure fait changer des points isolés : on ne garde que ceux dont le voisinage change aussi
    v = diff.astype(np.int16)
    voisins = sum(np.roll(np.roll(v, i, 0), j, 1) for i in (-2, 0, 2) for j in (-2, 0, 2))
    diff = diff & (voisins >= 7)
    plus_pres = diff & deux & (m < r)
    part = 100 * float(diff.sum()) / max(int(deux.sum()), 1)
    rep = {"reference": True, "reference_posee": E.ref_date, "seuil_m": seuil, "part_changee_pct": round(part, 2),
           "mouvement": bool(part > 0.5)}
    if plus_pres.sum() > 1500:
        vs, us = np.nonzero(plus_pres)
        x, y, z = points(m)
        rep["chose_apparue"] = {"pixels": int(plus_pres.sum()), "boite_image": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
                                "ou_dans_l_image": zone(float(np.median(us)), float(np.median(vs))), "distance_m": arrondi(np.nanmedian(m[plus_pres])),
                                "position_m": {"droite": arrondi(np.nanmedian(x[plus_pres])), "devant": arrondi(np.nanmedian(z[plus_pres]))},
                                "largeur_m": arrondi(np.nanpercentile(x[plus_pres], 97) - np.nanpercentile(x[plus_pres], 3)),
                                "hauteur_m": arrondi(np.nanpercentile(y[plus_pres], 97) - np.nanpercentile(y[plus_pres], 3))}
    return rep


def png(a):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def image_profondeur(m):
    ok = ~np.isnan(m)
    g = np.zeros(m.shape, np.uint8)
    if ok.any():
        lo, hi = np.nanpercentile(m, 2), np.nanpercentile(m, 98)
        g[ok] = (255 - np.clip((m[ok] - lo) / max(hi - lo, 1e-6), 0, 1) * 215).astype(np.uint8)
    return png(g)


def image_dessus(m, demi_largeur=3.0, profondeur=6.0, px=100):
    """Vue de dessus : la Kinect est en bas au milieu, un carreau de la grille = 1 m."""
    x, y, z = points(m)
    ok = ~np.isnan(z) & (y > -1.2) & (y < 1.5)
    w, h = int(2 * demi_largeur * px), int(profondeur * px)
    img = np.full((h, w, 3), 18, np.uint8)
    for k in range(int(profondeur) + 1):
        img[min(h - 1, h - 1 - k * px), :, :] = 45
    for k in range(int(2 * demi_largeur) + 1):
        img[:, min(w - 1, k * px), :] = 45
    c = ((x[ok] + demi_largeur) * px).astype(int)
    l = (h - 1 - z[ok] * px).astype(int)
    dans = (c >= 0) & (c < w) & (l >= 0) & (l < h)
    hauteur = np.clip((y[ok][dans] + 1.2) / 2.7, 0, 1)
    img[l[dans], c[dans]] = np.stack([60 + 195 * hauteur, 220 - 120 * hauteur, 255 - 200 * hauteur], 1).astype(np.uint8)
    img[h - 8:h, w // 2 - 6:w // 2 + 6] = (255, 255, 255)
    return png(img)


def nuage_binaire(m, boite=False):
    x, y, z = points(m, PAS)
    ok = ~np.isnan(z)
    if boite:                                     # mode statique : seulement ce qui est dans la boîte (ce qui sera gardé)
        b = E.boite
        with np.errstate(invalid="ignore"):
            ok &= (x >= b["xmin"]) & (x <= b["xmax"]) & (y >= b["ymin"]) & (y <= b["ymax"]) & (z >= b["zmin"]) & (z <= b["zmax"])
        ok &= hors_fond(m)[::PAS, ::PAS]
    xyz = np.stack([x[ok], y[ok], z[ok]], 1)
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")          # millimètres
    corps = struct.pack("<II", len(q), 1 if COULEUR else 0) + q.tobytes()
    if COULEUR:
        with E.verrou:
            v = None if E.rvb is None else E.rvb[::PAS, ::PAS][ok].astype(np.float32)
        if v is None:
            v = np.full((len(q), 3), 128, np.float32)
        haut = max(float(np.percentile(v, 98.5)), 40.0)             # pièce sombre : on remonte la lumière
        corps += (np.clip(v / haut, 0, 1) ** 0.6 * 255).astype(np.uint8).tobytes()
    return corps


PAGE = r"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Kinect en direct</title>
<style>
html,body{margin:0;height:100%;background:#0b0e13;color:#dfe6ee;font:14px/1.45 "Segoe UI",system-ui,sans-serif;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;cursor:grab}
#p{position:fixed;left:14px;top:14px;width:290px;background:#141a23e6;border:1px solid #263041;border-radius:10px;padding:12px 14px}
h1{font-size:15px;margin:0 0 8px}
.l{display:flex;justify-content:space-between;padding:2px 0;border-bottom:1px solid #1e2734}
.l b{font-weight:600;color:#fff}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:3px;margin:8px 0}
.g div{background:#1b2431;border-radius:5px;text-align:center;padding:5px 0;font-variant-numeric:tabular-nums}
button{background:#1f2a3a;color:#dfe6ee;border:1px solid #33425a;border-radius:6px;padding:5px 9px;margin:3px 3px 0 0;cursor:pointer;font:inherit}
button:hover{background:#2a3850}
#m{margin-top:8px;color:#ffd27a;min-height:20px}
small{color:#8a97a8}
a{color:#7ab8ff}
</style></head><body><canvas id="c"></canvas>
<div id="p"><h1>Kinect en direct</h1>
<div class="l"><span>Points affichés</span><b id="np">–</b></div>
<div class="l"><span>Images par seconde</span><b id="ips">–</b></div>
<div class="l"><span>Part mesurée</span><b id="pm">–</b></div>
<div class="l"><span>Le plus proche</span><b id="pp">–</b></div>
<div class="l"><span>Au centre</span><b id="ce">–</b></div>
<div class="l"><span>Inclinaison</span><b id="an">–</b></div>
<div class="g" id="g"></div><small>Distance médiane par zone de l'image, en mètres</small>
<div style="margin-top:8px">
<button id="bc">Couleur : réelle</button><button id="bp">Points : 2</button><button id="bs">Pause</button>
<button id="bh">Incliner +5°</button><button id="bb">Incliner −5°</button>
<button id="br">Poser la référence</button><button id="bv">Vue de dessus</button>
<button id="be" style="background:#1d3b2a;border-color:#2f6b47">Enregistrer un scan</button></div>
<button id="bx" style="display:none">Voir le scan reconstruit</button>
<div id="e" style="margin-top:8px;font-size:15px;font-weight:600"></div><div id="r" style="margin-top:4px;color:#9fd0ff"></div>
<div id="m"></div>
<small>Souris : glisser pour tourner, molette pour zoomer, clic droit pour déplacer. Données pour un agent : <a href="/api/aide">/api/aide</a></small></div>
<script>
const c=document.getElementById('c'),gl=c.getContext('webgl',{antialias:true});
const VS=`attribute vec3 p;attribute vec3 rvb;uniform mat4 m;uniform float taille;uniform float mode;varying vec3 col;
vec3 pal(float t){t=clamp(t,0.,1.);return clamp(vec3(1.5-abs(4.*t-3.),1.5-abs(4.*t-2.),1.5-abs(4.*t-1.)),0.,1.);}
void main(){gl_Position=m*vec4(p,1.);gl_PointSize=taille;float t=mode<.5?(p.z-.5)/4.5:(p.y+1.2)/2.6;col=mode>1.5?rvb:pal(1.-t);}`;
const FS=`precision mediump float;varying vec3 col;void main(){gl_FragColor=vec4(col,1.);}`;
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o}
const pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,VS));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,FS));gl.linkProgram(pr);gl.useProgram(pr);
const buf=gl.createBuffer(),bufC=gl.createBuffer(),aC=gl.getAttribLocation(pr,'rvb'),aP=gl.getAttribLocation(pr,'p'),uM=gl.getUniformLocation(pr,'m'),uT=gl.getUniformLocation(pr,'taille'),uMo=gl.getUniformLocation(pr,'mode');
let n=0,lacet=0.35,tangage=0.15,dist=2.6,cible=[0,0,1.2],mode=2,taille=2,pause=false,aCouleur=false;
function mul(a,b){const o=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s}return o}
function persp(f,a,n,r){const t=1/Math.tan(f/2);return new Float32Array([t/a,0,0,0,0,t,0,0,0,0,(r+n)/(n-r),-1,0,0,2*r*n/(n-r),0])}
function vue(){const cy=Math.cos(lacet),sy=Math.sin(lacet),cp=Math.cos(tangage),sp=Math.sin(tangage);
 const o=[cible[0]+dist*sy*cp,cible[1]+dist*sp,cible[2]-dist*cy*cp];
 let f=[cible[0]-o[0],cible[1]-o[1],cible[2]-o[2]];const fl=Math.hypot(...f);f=f.map(v=>v/fl);
 let s=[f[1]*0-f[2]*1,f[2]*0-f[0]*0,f[0]*1-f[1]*0];const sl=Math.hypot(...s);s=s.map(v=>v/sl);
 const u=[s[1]*f[2]-s[2]*f[1],s[2]*f[0]-s[0]*f[2],s[0]*f[1]-s[1]*f[0]];
 return new Float32Array([s[0],u[0],-f[0],0,s[1],u[1],-f[1],0,s[2],u[2],-f[2],0,-(s[0]*o[0]+s[1]*o[1]+s[2]*o[2]),-(u[0]*o[0]+u[1]*o[1]+u[2]*o[2]),f[0]*o[0]+f[1]*o[1]+f[2]*o[2],1])}
function dessine(){const w=c.clientWidth*devicePixelRatio,h=c.clientHeight*devicePixelRatio;if(c.width!=w||c.height!=h){c.width=w;c.height=h}
 gl.viewport(0,0,w,h);gl.clearColor(.043,.055,.075,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
 // l'axe X est inversé pour que la droite de la pièce soit à droite de l'écran
 const miroir=new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
 gl.uniformMatrix4fv(uM,false,mul(mul(persp(1.0,w/h,.05,60),vue()),miroir));gl.uniform1f(uT,taille*devicePixelRatio);gl.uniform1f(uMo,mode);
 gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.enableVertexAttribArray(aP);gl.vertexAttribPointer(aP,3,gl.FLOAT,false,0,0);
 if(aCouleur){gl.bindBuffer(gl.ARRAY_BUFFER,bufC);gl.enableVertexAttribArray(aC);gl.vertexAttribPointer(aC,3,gl.UNSIGNED_BYTE,true,0,0)}else{gl.disableVertexAttribArray(aC);gl.vertexAttrib3f(aC,.6,.6,.6)}
 gl.drawArrays(gl.POINTS,0,n);requestAnimationFrame(dessine)}
let vueScan=false;
async function chargeScan(){const rp=await fetch('/scan.bin',{cache:'no-store'});if(!rp.ok)return;const b=await rp.arrayBuffer();const dv=new DataView(b),k=dv.getUint32(0,true);
 const q=new Int16Array(b,8,k*3),f=new Float32Array(k*3);for(let i=0;i<k*3;i++)f[i]=q[i]/1000;
 gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,f,gl.STATIC_DRAW);gl.bindBuffer(gl.ARRAY_BUFFER,bufC);gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(b,8+k*6,k*3),gl.STATIC_DRAW);
 aCouleur=true;n=k;mode=2;maj();document.getElementById('np').textContent=k.toLocaleString('fr')+' (scan)'}
async function nuage(){if(!pause&&!vueScan){try{const r=await fetch('/nuage.bin',{cache:'no-store'});const b=await r.arrayBuffer();const dv=new DataView(b),k=dv.getUint32(0,true),coul=dv.getUint32(4,true);
 const q=new Int16Array(b,8,k*3),f=new Float32Array(k*3);for(let i=0;i<k*3;i++)f[i]=q[i]/1000;
 gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,f,gl.DYNAMIC_DRAW);
 if(coul){gl.bindBuffer(gl.ARRAY_BUFFER,bufC);gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(b,8+k*6,k*3),gl.DYNAMIC_DRAW)}aCouleur=!!coul;if(!coul&&mode==2){mode=0;maj()}n=k;document.getElementById('np').textContent=k.toLocaleString('fr')}catch(e){}}
 setTimeout(nuage,90)}
const m2=v=>v==null?'–':v.toFixed(2).replace('.',',')+' m';
async function scene(){try{const s=await(await fetch('/api/scene',{cache:'no-store'})).json();
 ips.textContent=s.images_par_seconde;pm.textContent=s.part_mesuree_pct+' %';pp.textContent=m2(s.distance_m.plus_proche)+' ('+(s.objet_le_plus_proche.ou_dans_l_image||'?')+')';
 ce.textContent=m2(s.distance_m.centre);an.textContent=s.inclinaison_deg+'°';
 g.innerHTML=s.grille_3x3_m.valeurs.flat().map(v=>'<div>'+(v==null?'–':v.toFixed(2).replace('.',','))+'</div>').join('');
 const en=s.enregistrement;enr=en.actif;be.textContent=enr?'Arrêter le scan':'Enregistrer un scan';be.style.background=enr?'#5a1f1f':'#1d3b2a';
 if(enr){e.style.color=en.alerte?'#ff6b6b':(en.vitesse_pct>18?'#ffd27a':'#7ee2a0');document.body.style.boxShadow=en.alerte?'inset 0 0 0 10px #ff3b3b':'none';e.textContent='● '+en.images+' images, '+Math.round(en.duree_s)+' s — '+en.conseil+(en.perdues?' ('+en.perdues+' perdues)':'')}
 else if(en.dossier){document.body.style.boxShadow='none';e.style.color='#9fb3c8';e.textContent='Scan enregistré : '+en.images+' images'}
 if(!enr){const rc=await(await fetch('/api/reconstruction',{cache:'no-store'})).json();
  if(rc.etat&&rc.etat!='pas lancée'&&rc.etat!='aucun scan'){r.textContent=rc.etat=='terminé'?('Reconstruction terminée : '+rc.points_complets.toLocaleString('fr')+' points, '+rc.etendue_m.largeur+' × '+rc.etendue_m.profondeur+' m, caméra déplacée de '+rc.chemin_parcouru_m+' m'+(rc.bonds_ignores||rc.recalages_impossibles?' ('+(rc.bonds_ignores+rc.recalages_impossibles)+' images mal recalées)':'')):('Reconstruction : '+rc.etat+(rc.image?' '+rc.image+'/'+rc.images_total:''));
   bx.style.display=rc.etat=='terminé'?'inline-block':'none'}}
 if(s.reference_posee){const mv=await(await fetch('/api/mouvement',{cache:'no-store'})).json();
  m.textContent=mv.chose_apparue?('Quelque chose de nouveau à '+m2(mv.chose_apparue.distance_m)+', '+mv.chose_apparue.ou_dans_l_image+' (environ '+m2(mv.chose_apparue.largeur_m)+' de large, '+m2(mv.chose_apparue.hauteur_m)+' de haut)'):(mv.mouvement?'La scène a changé ('+mv.part_changee_pct+' %)':'Rien de nouveau depuis la référence')}}catch(e){}
 setTimeout(scene,700)}
let glisse=0,px=0,py=0;c.oncontextmenu=e=>e.preventDefault();
c.onmousedown=e=>{glisse=e.button==2?2:1;px=e.clientX;py=e.clientY};onmouseup=()=>glisse=0;
onmousemove=e=>{if(!glisse)return;const dx=e.clientX-px,dy=e.clientY-py;px=e.clientX;py=e.clientY;
 if(glisse==1){lacet-=dx*.006;tangage=Math.max(-1.5,Math.min(1.5,tangage+dy*.006))}else{cible[0]-=dx*.004*Math.cos(lacet);cible[2]-=dx*.004*Math.sin(lacet);cible[1]+=dy*.004}};
c.onwheel=e=>{dist=Math.max(.4,Math.min(20,dist*(1+Math.sign(e.deltaY)*.1)));e.preventDefault()};
function maj(){bc.textContent='Couleur : '+['distance','hauteur','réelle'][mode]}
bc.onclick=()=>{mode=(mode+1)%(aCouleur?3:2);maj()};
bp.onclick=()=>{taille=taille%4+1;bp.textContent='Points : '+taille};
bs.onclick=()=>{pause=!pause;bs.textContent=pause?'Reprendre':'Pause'};
let angle=0;async function inc(d){angle=Math.max(-27,Math.min(27,angle+d));await fetch('/api/incliner?deg='+angle)}
bh.onclick=()=>inc(5);bb.onclick=()=>inc(-5);
br.onclick=async()=>{await fetch('/api/reference');m.textContent='Référence posée'};
bv.onclick=()=>window.open('/api/dessus.png');
let enr=false;be.onclick=async()=>{const arret=enr;await fetch('/api/enregistrer?on='+(enr?0:1));
 if(arret){r.textContent='Reconstruction lancée sur la carte graphique…';setTimeout(()=>fetch('/api/reconstruire'),1500)}else{vueScan=false;bx.textContent='Voir le scan reconstruit'}};
bx.onclick=async()=>{vueScan=!vueScan;bx.textContent=vueScan?'Revenir au direct':'Voir le scan reconstruit';if(vueScan)await chargeScan()};
dessine();nuage();scene();
// http://127.0.0.1:8765/#scan ouvre directement le dernier scan reconstruit
if(location.hash=='#scan'){vueScan=true;bx.style.display='inline-block';bx.textContent='Revenir au direct';dist=7;cible=[0,0.3,2.5];tangage=0.6;chargeScan()}
</script></body></html>"""


class Service(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def envoyer(self, corps, typ="application/json; charset=utf-8", code=200):
        if isinstance(corps, (dict, list)):
            corps = json.dumps(corps, ensure_ascii=False, indent=1).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def do_POST(self):
        """Une seule adresse en écriture : /api/edition, qui ajoute une correction à un scan (ou retire la dernière)."""
        u = urlparse(self.path)
        if self.client_address[0] not in ("127.0.0.1", "::1") or u.path not in ("/api/edition", "/api/retouche"):
            return self.envoyer({"erreur": "réservé au PC lui-même"}, code=403)
        if u.path == "/api/retouche":
            # les points du modèle retouchés dans l'éditeur (aplanis, supprimés) : entiers 16 bits en mm, -32768 = point supprimé
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            f = os.path.join(SCANS, dernier_scan(q.get("dossier")) or "", "retouche-" + os.path.basename(q.get("nom", "scan")) + ".dat")
            corps = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if q.get("effacer"):
                if os.path.exists(f):
                    os.replace(f, f + ".ancien")
                return self.envoyer({"efface": True})
            with open(f, "wb") as fo:
                fo.write(corps)
            return self.envoyer({"octets": len(corps)})
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            nom_s, base = dernier_scan(d.get("dossier")) or "", os.path.basename(d.get("nom", "scan"))
            f = os.path.join(SCANS, nom_s, "edition" + ("" if base == "scan" else "-" + base) + ".json")
            ops = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else []
            if d.get("annuler"):
                ops = ops[:-1]
            elif d.get("op", {}).get("type") in ("ecarter", "deplacer", "lisser"):
                ops.append(d["op"])
            else:
                return self.envoyer({"erreur": "correction inconnue"}, code=400)
            with open(f, "w", encoding="utf-8") as fo:
                json.dump(ops, fo, ensure_ascii=False)
            return self.envoyer({"corrections": len(ops)})
        except Exception as e:
            return self.envoyer({"erreur": str(e)}, code=500)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if self.client_address[0] not in ("127.0.0.1", "::1") and u.path not in OUVERT_AU_RESEAU:
            return self.envoyer({"erreur": "réservé au PC lui-même"}, code=403)
        try:
            if u.path == "/":
                return self.envoyer(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            if u.path == "/api/aide":
                return self.envoyer({"service": "Kinect en direct", "aide": __doc__.strip().split("\n")})
            if u.path == "/api/arret":
                E.actif = False
                self.envoyer({"arret": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if u.path == "/api/enregistrer":
                if "on" not in q:
                    return self.envoyer(etat_enregistrement())       # sans paramètre : on lit l'état, on ne démarre rien
                return self.envoyer(enregistrement(q["on"] not in ("0", "non", "false"), q.get("mode")))
            if u.path == "/api/reconstruire":
                return self.envoyer(reconstruire(q.get("dossier"), q.get("pas", 1), q.get("voxel", 0.01)))
            if u.path == "/api/reconstruction":
                return self.envoyer(etat_reconstruction(q.get("dossier")))
            if u.path == "/api/scans":
                noms = sorted(x for x in os.listdir(SCANS) if os.path.isdir(os.path.join(SCANS, x))) if os.path.isdir(SCANS) else []
                return self.envoyer([dict(etat_reconstruction(x), dossier=x, images=len(os.listdir(os.path.join(SCANS, x, "color")))) for x in noms])
            if u.path == "/direct":
                # la page du direct est relue à chaque appel : on peut la modifier sans relancer le service
                return self.envoyer(open(os.path.join(K.ICI, "reconstruction", "direct.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/statique":
                # une seule page de capture pour les deux modes : /statique ouvre /direct en mode « Kinect fixe »
                self.send_response(302); self.send_header("Location", "/direct?mode=statique"); self.end_headers(); return
            if u.path == "/api/fond":
                # ?prendre=1 : médiane de 15 images du décor vide (le sujet hors du cadre) ; ?effacer=1 : oublier le fond
                if q.get("effacer"):
                    E.fond, E.fond_date = None, None
                elif q.get("prendre"):
                    tas = []
                    for _ in range(15):
                        with E.verrou:
                            d = None if E.brut is None else E.brut.copy()
                        if d is not None:
                            tas.append(d)
                        time.sleep(0.07)
                    if tas:
                        pile = np.stack(tas).astype(np.float32); pile[pile == 0] = np.nan
                        with np.errstate(all="ignore"):
                            E.fond = np.nan_to_num(np.nanmedian(pile, 0), nan=0).astype(np.uint16)
                        E.fond_date = time.strftime("%H:%M:%S")
                return self.envoyer({"fond": E.fond is not None, "fond_date": E.fond_date})
            if u.path == "/api/boite":
                for k in E.boite:
                    if k in q:
                        E.boite[k] = round(float(q[k]), 3)
                r = dict(E.boite, inclinaison_deg=E.angle, fond_date=E.fond_date)
                m2 = metres()
                if m2 is not None:
                    g = dans_boite(m2)
                    r["points_dans_la_boite"] = int(g.sum())
                    r["distance_mediane_m"] = arrondi(np.nanmedian(m2[g])) if g.any() else None
                r["enregistrement"] = etat_enregistrement()
                return self.envoyer(r)
            if u.path == "/rejeu":
                # le rejeu-éditeur d'un scan : la version corrigée si elle existe, sinon l'originale
                nom_s, base = dernier_scan(q.get("dossier")) or "", os.path.basename(q.get("nom", "scan"))
                # le nom part dans une commande du conteneur (sh -c) : seulement lettres, chiffres, tiret, point, souligné
                if not base or len(base) > 64 or any(not (c.isascii() and (c.isalnum() or c in "-_.")) for c in base):
                    return self.envoyer({"erreur": "nom invalide"}, code=400)
                for cand in ("rejeu-" + base + "-edite.html", "rejeu.html" if base == "scan" else "rejeu-" + base + ".html"):
                    f = os.path.join(SCANS, nom_s, cand)
                    if os.path.exists(f):
                        return self.envoyer(open(f, "rb").read(), "text/html; charset=utf-8")
                return self.envoyer({"erreur": "pas de rejeu pour ce scan : lancer reconstruction\\rejeu.py"}, code=404)
            if u.path == "/api/retouche":
                f = os.path.join(SCANS, dernier_scan(q.get("dossier")) or "", "retouche-" + os.path.basename(q.get("nom", "scan")) + ".dat")
                if not os.path.exists(f):
                    return self.envoyer({"erreur": "aucune retouche"}, code=404)
                return self.envoyer(open(f, "rb").read(), "application/octet-stream")
            if u.path in ("/api/edition", "/api/refonte", "/api/refondre"):
                nom_s, base = dernier_scan(q.get("dossier")) or "", os.path.basename(q.get("nom", "scan"))
                # le nom part dans une commande du conteneur (sh -c) : seulement lettres, chiffres, tiret, point, souligné
                if not base or len(base) > 64 or any(not (c.isascii() and (c.isalnum() or c in "-_.")) for c in base):
                    return self.envoyer({"erreur": "nom invalide"}, code=400)
                suf = "" if base == "scan" else "-" + base
                if u.path == "/api/edition":
                    f = os.path.join(SCANS, nom_s, "edition" + suf + ".json")
                    ops = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else []
                    return self.envoyer([{k: v for k, v in o.items() if k not in ("echantillon", "G")} for o in ops])
                if u.path == "/api/refonte":
                    f = os.path.join(SCANS, nom_s, "refonte" + suf + ".json")
                    return self.envoyer(json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {"etat": "aucune"})
                # /api/refondre : applique les corrections et refond, dans le conteneur, puis refabrique le rejeu
                with open(os.path.join(SCANS, nom_s, "refonte" + suf + ".json"), "w", encoding="utf-8") as fo:
                    json.dump({"etat": "démarrage"}, fo)
                cmd = ["docker", "run", "--rm", "--gpus", "all", "-v", SCANS + ":/scans", "-v", os.path.join(K.ICI, "reconstruction") + ":/r:ro", "kinect-o3d", "sh", "-c",
                       "python /r/refondre.py /scans/%s --nom %s && python /r/rejeu.py /scans/%s --nom %s-edite --fini refonte%s.json" % (nom_s, base, nom_s, base, suf)]
                journal = open(os.path.join(SCANS, nom_s, "refonte" + suf + ".log"), "w")
                subprocess.Popen(cmd, stdout=journal, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return self.envoyer({"lance": True})
            if u.path in ("/direct.bin", "/direct.json"):
                f = os.path.join(SCANS, dernier_scan(q.get("dossier")) or "", u.path[1:])
                if not os.path.exists(f):
                    return self.envoyer({"erreur": "pas de reconstruction en direct pour ce scan"}, code=404)
                return self.envoyer(open(f, "rb").read(), "application/octet-stream" if f.endswith(".bin") else "application/json; charset=utf-8")
            if u.path == "/scan.bin":
                f = os.path.join(SCANS, dernier_scan(q.get("dossier")) or "", os.path.basename(q.get("nom", "scan")) + ".bin")
                return self.envoyer(open(f, "rb").read(), "application/octet-stream") if os.path.exists(f) else self.envoyer({"erreur": "pas de scan reconstruit"}, code=404)
            if u.path == "/api/accel":
                a = getattr(E, "accel", None)
                return self.envoyer({"erreur": "pas encore de mesure"} if not a else {"x": a[0], "y": a[1], "z": a[2], "unites_par_g": 819, "norme_g": round(float(np.linalg.norm(a[:3])) / 819, 3), "age_ms": round((time.time() - a[3]) * 1000)})
            if u.path == "/api/incliner":
                deg = max(-27, min(27, int(float(q.get("deg", 0)))))
                return self.envoyer({"demande_deg": deg, "code": K.lib.freenect_sync_set_tilt_degs(deg, 0)})
            if u.path == "/api/led":
                return self.envoyer({"led": q.get("c"), "code": K.lib.freenect_sync_set_led(K.LED[q.get("c", "vert")], 0)})
            m = metres()
            if m is None:
                return self.envoyer({"erreur": "pas encore d'image", "detail": E.erreur}, code=503)
            if u.path == "/nuage.bin":
                return self.envoyer(nuage_binaire(m), "application/octet-stream")
            if u.path == "/boite.bin":
                return self.envoyer(nuage_binaire(m, boite=True), "application/octet-stream")
            if u.path == "/api/scene":
                return self.envoyer(api_scene(m))
            if u.path == "/api/proche":
                return self.envoyer(api_proche(m))
            if u.path == "/api/distance":
                x, y = int(q.get("x", LARG // 2)), int(q.get("y", HAUT // 2))
                c = m[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
                return self.envoyer({"pixel": [x, y], "distance_m": arrondi(np.nanmedian(c)) if (~np.isnan(c)).any() else None, "ou_dans_l_image": zone(x, y)})
            if u.path == "/api/reference":
                tas = []
                for _ in range(6):
                    tas.append(metres())
                    time.sleep(0.12)
                E.reference = np.nanmedian(np.stack(tas), 0)
                E.ref_date = time.strftime("%H:%M:%S")
                return self.envoyer({"reference_posee": E.ref_date})
            if u.path == "/api/mouvement":
                return self.envoyer(api_mouvement(m, float(q.get("seuil", 0.12))))
            if u.path == "/api/apercu.png":
                return self.envoyer(apercu_boite(m), "image/png")
            if u.path == "/api/profondeur.png":
                return self.envoyer(image_profondeur(m), "image/png")
            if u.path == "/api/couleur.png":
                with E.verrou:
                    v = None if E.rvb is None else E.rvb.copy()
                return self.envoyer(png(v), "image/png") if v is not None else self.envoyer({"erreur": "service lancé sans la couleur"}, code=404)
            if u.path == "/api/dessus.png":
                return self.envoyer(image_dessus(m), "image/png")
            self.envoyer({"erreur": "adresse inconnue", "voir": "/api/aide"}, code=404)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                self.envoyer({"erreur": str(e)}, code=500)
            except Exception:
                pass


def main():
    nombres = [a for a in sys.argv[1:] if a.isdigit()]
    port = int(nombres[0]) if nombres else 8765
    threading.Thread(target=boucle_capture, daemon=True).start()
    threading.Thread(target=boucle_ecriture, daemon=True).start()
    threading.Thread(target=boucle_accel, daemon=True).start()
    lire_angle()
    srv = ThreadingHTTPServer(("0.0.0.0" if RESEAU else "127.0.0.1", port), Service)
    print("Kinect en direct : http://127.0.0.1:%d/  (arrêt propre : /api/arret)" % port, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        E.actif = False
        time.sleep(0.4)
        K.arret()


if __name__ == "__main__":
    main()
