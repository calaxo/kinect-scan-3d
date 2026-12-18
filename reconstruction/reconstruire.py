"""Reconstruit un scan Kinect (dossier color/ + depth/ + intrinsic.json) sur la carte graphique.

Tourne dans le conteneur « kinect-o3d » (Open3D avec CUDA). Méthode : le SLAM dense d'Open3D, c'est-à-dire
pour chaque image, on la recale sur le modèle déjà construit, puis on l'y fond (volume TSDF en blocs).

    python reconstruire.py /scans/<dossier> [--pas 1] [--voxel 0.01] [--max 3.5] [--fin N]

Écrit dans le dossier du scan :
    progression.json   avancement, cadence, images mal recalées (relu par le service pour suivre en direct)
    scan.ply           le nuage de points coloré complet
    scan.bin           le même, allégé, au format de la page web (entier 16 bits en mm + couleurs)
    trajectoire.json   la position de la caméra à chaque image

Limite d'Open3D : son recalage n'a pas de « relocalisation » (si le suivi décroche, la suite part de travers).
Ce script l'ajoute : pendant que le suivi est bon, il garde des images repères (points remarquables de l'image
couleur + leur position 3D dans la pièce). Quand le suivi est perdu, il cherche ces points dans l'image courante
(un mur décoré, un coin du ruban de LED, un meuble) et en déduit où est la caméra. Option --sans-reperes pour l'éteindre.
"""
import glob, json, os, struct, sys, time
import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    dossier = sys.argv[1]
    pas, voxel, dmax = arg("--pas", 1, int), arg("--voxel", 0.01), arg("--max", 3.5)
    couleurs = sorted(glob.glob(os.path.join(dossier, "color", "*.jpg")))[::pas]
    profs = sorted(glob.glob(os.path.join(dossier, "depth", "*.png")))[::pas]
    # Long scan (plus de 6 000 images, soit 3 min 20) : à 1 cm et toutes les images, la mémoire de la carte graphique (8 Go)
    # se remplit et le calcul se fige (vu à l'image 15 660). Sans réglage demandé, on allège tout seul.
    if len(couleurs) > 6000 and "--pas" not in sys.argv and "--voxel" not in sys.argv and "--suivre" not in sys.argv:
        pas, voxel = 2, 0.015
        couleurs, profs = couleurs[::2], profs[::2]
        print("long scan : une image sur deux, cubes de 1,5 cm", flush=True)
    fin = arg("--fin", 0, int)                       # ne traiter que les N premières images (0 = toutes)
    if fin:
        couleurs, profs = couleurs[:fin], profs[:fin]
    n = min(len(couleurs), len(profs))
    couleurs, profs = couleurs[:n], profs[:n]
    # --suivre : le scan est EN COURS d'enregistrement. On traite les images à mesure qu'elles arrivent sur le disque, on en
    # saute quand on prend du retard, et on s'arrête quand le service a posé le fichier « fin » et que tout est traité.
    suivre = "--suivre" in sys.argv
    f_fin = os.path.join(dossier, "fin")

    def arrivees():
        """Ajoute aux listes les images arrivées depuis le dernier appel (numéros consécutifs ; les 2 dernières attendent,
        elles peuvent être en cours d'écriture, sauf si l'enregistrement est fini)."""
        termine = os.path.exists(f_fin)
        k = int(os.path.basename(couleurs[-1])[:6]) + 1 if couleurs else 0
        trous = 0
        while trous < 40:
            c, p = os.path.join(dossier, "color", "%06d.jpg" % k), os.path.join(dossier, "depth", "%06d.png" % k)
            if os.path.exists(c) and os.path.exists(p):
                if not termine and not os.path.exists(os.path.join(dossier, "depth", "%06d.png" % (k + 2))):
                    break
                couleurs.append(c); profs.append(p); trous = 0
            else:
                trous += 1                           # une image perdue à l'enregistrement laisse un trou dans les numéros
            k += 1
        return termine

    if suivre:
        couleurs, profs = [], []
        t_att = time.time()
        while not couleurs and time.time() - t_att < 120:
            if arrivees():
                break
            time.sleep(0.05)
        n = len(couleurs)
        if not n:
            raise SystemExit("aucune image n'est arrivée")
    # --suite <dossier> : un scan de complément, traité comme la suite du premier. À son début le suivi est déclaré
    # perdu : il n'est fondu dans le modèle qu'une fois sa position retrouvée sur les repères du premier scan.
    debut_suite, attente, nom = None, False, arg("--nom", "scan", str)
    suite_commencee = False
    if "--suite" in sys.argv:
        d2 = sys.argv[sys.argv.index("--suite") + 1]
        c2, p2 = sorted(glob.glob(os.path.join(d2, "color", "*.jpg")))[::pas], sorted(glob.glob(os.path.join(d2, "depth", "*.png")))[::pas]
        m2 = min(len(c2), len(p2))
        debut_suite = n
        couleurs, profs, n = couleurs + c2[:m2], profs + p2[:m2], n + m2
    K = json.load(open(os.path.join(dossier, "intrinsic.json")))["intrinsic_matrix"]
    intr = o3c.Tensor(np.array([[K[0], 0, K[6]], [0, K[4], K[7]], [0, 0, 1]], dtype=np.float64))
    appareil = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    prog_f = os.path.join(dossier, "progression.json" if "--nom" not in sys.argv else "progression-" + arg("--nom", "scan", str) + ".json")

    def progression(**k):
        k.update(dossier=os.path.basename(dossier.rstrip("/")), images_total=n, appareil=str(appareil), voxel_m=voxel, heure=time.strftime("%H:%M:%S"))
        # Le fichier est relu en permanence par le service (sous Windows, un fichier ouvert ne se remplace pas) :
        # on réessaie, et un échec d'écriture de l'avancement ne doit jamais arrêter la reconstruction.
        texte = json.dumps(k, ensure_ascii=False)
        for _ in range(4):
            try:
                with open(prog_f, "w") as f:
                    f.write(texte)
                break
            except OSError:
                time.sleep(0.05)

    progression(etat="démarrage", image=0)
    T = o3c.Tensor(np.identity(4))
    modele = o3d.t.pipelines.slam.Model(voxel, 16, 80000, T, appareil)
    ref = o3d.t.io.read_image(profs[0])
    entree = o3d.t.pipelines.slam.Frame(ref.rows, ref.columns, intr, appareil)
    rendu = o3d.t.pipelines.slam.Frame(ref.rows, ref.columns, intr, appareil)
    poses, rates, sauts, faibles, t0 = [], 0, 0, 0, time.time()
    etats = []
    suite, perdu_a, reprises = 0, None, []          # suivi du décrochage : images refusées d'affilée
    seuil_mesure = arg("--mesure", 0.35)             # part minimale de l'image qui doit porter une distance utilisable
    bond_m, bond_deg = arg("--bond", 0.06), arg("--bond-deg", 6.0)   # déplacement maximal crédible entre deux images
    # --- repères visuels pour retrouver la position après une perte du suivi ---
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    Kcv = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    orb, apparieur = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING)
    reperes, retrouvailles, essais, bonnes, t_rep, derives = [], [], 0, 0, 0.0, []      # reperes : (image, descripteurs, points 3D dans la pièce)
    avec_reperes = "--sans-reperes" not in sys.argv

    def remarquables(i, p):
        gris = cv2.imread(couleurs[i], cv2.IMREAD_GRAYSCALE)
        kp, desc = orb.detectAndCompute(gris, None)
        if desc is None or len(kp) < 30:
            return None
        uv = np.array([k.pt for k in kp], dtype=np.float64)
        z = p[np.clip(uv[:, 1].round().astype(int), 0, p.shape[0] - 1), np.clip(uv[:, 0].round().astype(int), 0, p.shape[1] - 1)] / 1000.0
        return uv, desc, z

    def ajouter_repere(i, p, Tn):
        r = remarquables(i, p)
        if r is None:
            return
        uv, desc, z = r
        ok = (z > 0.4) & (z < dmax)
        if ok.sum() < 60:
            return
        cam = np.stack([(uv[ok, 0] - cx) * z[ok] / fx, (uv[ok, 1] - cy) * z[ok] / fy, z[ok], np.ones(ok.sum())], 1)
        reperes.append((i, desc[ok], (Tn @ cam.T).T[:, :3]))

    def retrouver(i, p, avant=None):
        """Position de la caméra d'après les repères, ou None. Rend (matrice caméra → pièce, nombre de points concordants)."""
        r = remarquables(i, p)
        if r is None:
            return None
        uv, desc, _ = r
        candidats = []
        for (ij, dj, mj) in reperes:
            if avant is not None and ij > avant:
                break                                    # contrôle de dérive : seulement les repères anciens
            paires = apparieur.knnMatch(desc, dj, k=2)
            bons = [a for a, b in (x for x in paires if len(x) == 2) if a.distance < 0.75 * b.distance]
            if len(bons) >= 20:
                candidats.append((len(bons), bons, mj))
        candidats.sort(key=lambda c: -c[0])
        objet, image = [], []
        for _, bons, mj in candidats[:4]:
            objet += [mj[m.trainIdx] for m in bons]
            image += [uv[m.queryIdx] for m in bons]
        if len(objet) < 30:
            return None
        ok, rvec, tvec, dedans = cv2.solvePnPRansac(np.array(objet), np.array(image), Kcv, None, iterationsCount=400, reprojectionError=3.0)
        if not ok or dedans is None or len(dedans) < 30:
            return None
        M = np.identity(4)
        M[:3, :3], M[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        return np.linalg.inv(M), len(dedans)

    # --- accéléromètre de la Kinect (accel.csv, écrit par le service) : il dit où est le bas à chaque image ---
    # Une position dont le « bas » s'écarte de plus de 15 degrés de celui du départ est fausse : on la refuse.
    bas_cam, bas_ref, refus_bas = {}, None, 0
    f_acc = os.path.join(dossier, "accel.csv")

    def charge_accel():
        nonlocal bas_ref
        if "--sans-accel" in sys.argv or not os.path.exists(f_acc):
            return
        try:
            lignes = open(f_acc).read().splitlines()
        except OSError:
            return
        for l in lignes:
            c = l.strip().split(",")
            if len(c) < 6:
                continue
            v = np.array([-float(c[2]), -float(c[3]), float(c[4])])
            if 0.8 < np.linalg.norm(v) / 819 < 1.2:
                bas_cam[os.path.join(dossier, "color", "%06d.jpg" % int(c[0]))] = v / np.linalg.norm(v)
        if bas_ref is None:
            debut = [bas_cam[c] for c in couleurs[:30] if c in bas_cam]
            if len(debut) >= 5:
                bas_ref = np.mean(debut, 0); bas_ref /= np.linalg.norm(bas_ref)

    if os.path.exists(f_acc) and "--sans-accel" not in sys.argv and not suivre:
        for dd in [dossier] + ([sys.argv[sys.argv.index("--suite") + 1]] if debut_suite else []):
            if not os.path.exists(os.path.join(dd, "accel.csv")):
                continue
            for l in open(os.path.join(dd, "accel.csv")):
                c = l.strip().split(",")
                v = np.array([-float(c[2]), -float(c[3]), float(c[4])])          # repère de la caméra (vérifié sur un scan)
                if 0.8 < np.linalg.norm(v) / 819 < 1.2:                          # hors de là, la main accélère trop : mesure inutilisable
                    bas_cam[os.path.join(dd, "color", "%06d.jpg" % int(c[0]))] = v / np.linalg.norm(v)
        debut = [bas_cam[c] for c in couleurs[:30] if c in bas_cam]
        if debut:
            bas_ref = np.mean(debut, 0); bas_ref /= np.linalg.norm(bas_ref)   # la première image fixe le repère du scan
    seuil_bas = arg("--bas-deg", 15.0)

    def bas_ok(i, M):
        g = bas_cam.get(couleurs[i])
        if bas_ref is None or g is None:
            return True
        return np.degrees(np.arccos(np.clip(float((M[:3, :3] @ g) @ bas_ref), -1, 1))) < seuil_bas

    # --- direct : toutes les N images, le modèle en cours, le trajet et les décisions sont écrits pour la page /direct ---
    pas_direct, journal = arg("--direct", 90, int), []
    f_dbin, f_djson = os.path.join(dossier, "direct.bin"), os.path.join(dossier, "direct.json")

    def note(i, genre, texte):
        if genre == "accel" and journal and journal[-1][1] == "accel" and i - journal[-1][0] < 30:
            return                                   # une ligne par rafale de refus, pas une par image
        journal.append([i, genre, texte])

    def ecrit(chemin, octets):
        for _ in range(6):
            try:
                with open(chemin, "wb") as fo:
                    fo.write(octets)
                return
            except OSError:
                time.sleep(0.05)

    def direct(i, fini=False):
        if not pas_direct:
            return
        try:
            # en direct pendant un enregistrement, l'affichage doit rester léger (téléphone en Wi-Fi) : points plus espacés, 120 000 au plus
            nu = modele.voxel_grid.extract_point_cloud(3.0, 3000000).to_legacy().voxel_down_sample(0.04 if suivre else 0.025)
            plafond_pts = 120000 if suivre else 400000
            maille = 0.04 if suivre else 0.025
            while len(nu.points) > plafond_pts and maille < 0.12:
                # pas de tirage au hasard : d'un rafraîchissement à l'autre ce ne seraient pas les mêmes points, et le modèle
                # semblerait hésiter. On espace simplement les points un peu plus.
                maille *= 1.25
                nu = nu.voxel_down_sample(maille)
            pts, cl = np.asarray(nu.points) * np.array([1, -1, 1]), np.asarray(nu.colors)
        except Exception:
            pts, cl = np.zeros((0, 3)), np.zeros((0, 3))
        qd = np.clip(pts * 1000, -32000, 32000).astype("<i2")
        ecrit(f_dbin, struct.pack("<II", len(qd), i) + qd.tobytes() + (np.clip(cl, 0, 1) * 255).astype(np.uint8).tobytes())
        info = dict(image=i, total=n, fini=fini, points=len(qd), etats="".join(str(e) for e in etats),
                    trajet=[[round(float(p[0, 3]), 3), round(float(-p[1, 3]), 3), round(float(p[2, 3]), 3)] for p in poses[::3]],
                    camera=[round(float(x), 4) for x in poses[-1][:3, :].ravel()] if poses else None,
                    en_direct=suivre, retard_images=retard, images_sautees=sautees, journal=journal[-60:], suivi="perdu" if suite >= 8 else "bon", debut_du_complement=debut_suite,
                    images_par_seconde=round((i + 1) / max(time.time() - t0, 0.01), 1), titre=os.path.basename(dossier.rstrip("/")))
        ecrit(f_djson, json.dumps(info, ensure_ascii=False).encode("utf-8"))

    i, dernier_traite, sautees, retard = -1, 0, 0, 0
    idm = 0
    while True:
        i += 1
        if suivre and i >= n:
            t_att = time.time()
            while True:
                fini_enr = arrivees(); n = len(couleurs)
                if i < n or fini_enr or time.time() - t_att > 20:
                    break
                time.sleep(0.01)
        if i >= n:
            break
        if suivre:
            if i % 15 == 0:
                arrivees(); n = len(couleurs)
                if bas_ref is None or i % 60 == 0:
                    charge_accel()
            retard = n - 1 - i
            # en retard sur l'enregistrement : on saute 1 image sur 2 (plus de 12 de retard), puis 3 sur 4 (plus de 45)
            if i > 0 and ((retard > 45 and i % 4) or (retard > 12 and i % 2)):
                sautees += 1
                poses.append(T.cpu().numpy()); etats.append(0)
                continue
        ecart_img = max(1, min(i - dernier_traite, 6))   # images écoulées depuis la dernière traitée : élargit le déplacement crédible
        if pas_direct and i % pas_direct == 0 and i > 0:
            direct(i)
        prof = o3d.t.io.read_image(profs[i])
        p = prof.as_tensor().numpy().reshape(ref.rows, ref.columns)
        utile = float(((p > 400) & (p < dmax * 1000)).mean())
        dernier_ancien, dernier_traite = dernier_traite, i
        if utile < seuil_mesure and i > 0:
            # image trop pauvre (trop près d'un objet, ou surface vide) : on ne s'y recale pas et on ne la fond pas,
            # pour ne pas abîmer le modèle ; la caméra est supposée immobile le temps que la vue redevienne lisible
            faibles += 1
            poses.append(T.cpu().numpy()); etats.append(0)
            continue
        entree.set_data_from_image("depth", prof.to(appareil))
        entree.set_data_from_image("color", o3d.t.io.read_image(couleurs[i]).to(appareil))
        refuse, retrouve = False, False
        if debut_suite is not None and i >= debut_suite and not suite_commencee:
            attente, suite, suite_commencee = True, max(suite, 8), True     # début du scan de complément : position inconnue
        perdu = (suite >= 8 and suite % 4 == 0) or (attente and suite % 2 == 0)
        controle = suite == 0 and i % 10 == 0 and "--sans-derive" not in sys.argv
        if i > 0 and avec_reperes and (perdu or controle) and reperes:
            # suivi perdu : on cherche les repères connus dans cette image.
            # Suivi bon : tous les tiers de seconde, on compare la position suivie à celle que donnent les repères ANCIENS
            # (plus de 10 secondes) ; un écart net veut dire que le suivi a glissé, et qu'un mur va être posé en double.
            essais += 1
            t1 = time.time()
            trouve = retrouver(i, p, None if perdu else i - 300)
            t_rep += time.time() - t1
            if trouve and controle:
                ecart = np.linalg.inv(T.cpu().numpy()) @ trouve[0]
                a_e = np.degrees(np.arccos(np.clip((np.trace(ecart[:3, :3]) - 1) / 2, -1, 1)))
                if trouve[1] < 80 or (np.linalg.norm(ecart[:3, 3]) < 0.08 and a_e < 4):
                    trouve = None                        # repères trop peu nombreux, ou position suivie déjà d'accord
                else:
                    derives.append([i, trouve[1], round(float(np.linalg.norm(ecart[:3, 3])), 2), round(float(a_e), 1)])
                    note(i, 'glissement', 'glissement vu : %d cm et %.0f degrés (%d points concordants)' % (round(derives[-1][2] * 100), derives[-1][3], trouve[1]))
            if trouve:
                essai = o3c.Tensor(trouve[0])
                modele.update_frame_pose(idm, essai)
                modele.synthesize_model_frame(rendu, 1000.0, 0.3, dmax, 8.0, False)
                try:
                    # contrôle : depuis cette position, la forme du modèle doit coller à l'image (à 25 cm et 15 degrés près)
                    r = modele.track_frame_to_model(entree, rendu, 1000.0, dmax, 0.07)
                    d = r.transformation.cpu().numpy()
                    angle = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
                    if np.linalg.norm(d[:3, 3]) < 0.25 and angle < 15 and bas_ok(i, (essai @ r.transformation).cpu().numpy()):
                        T, retrouve, attente = essai @ r.transformation, True, False
                        if perdu:
                            retrouvailles.append([i, trouve[1]])
                            note(i, 'retrouve', 'position retrouvée par les repères (%d points concordants)' % trouve[1])
                        else:
                            derives[-1].append('corrigée')
                            note(i, 'corrige', 'glissement corrigé')
                except Exception:
                    pass
                if not retrouve:
                    modele.update_frame_pose(idm, T)
                    modele.synthesize_model_frame(rendu, 1000.0, 0.3, dmax, 8.0, False)
        if attente and not retrouve:
            refuse = True                                # complément pas encore accroché : on ne tente pas le suivi image à image
        elif i > 0 and not retrouve:
            try:
                r = modele.track_frame_to_model(entree, rendu, 1000.0, dmax, 0.07)
                d = r.transformation.cpu().numpy()
                # à 30 images par seconde, plus de 6 cm ou 6 degrés entre deux images voisines (1,8 m/s) est un faux recalage
                angle = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
                if np.linalg.norm(d[:3, 3]) > bond_m * pas * ecart_img or angle > bond_deg * pas * ecart_img:
                    sauts += 1
                    refuse = True
                elif not bas_ok(i, (T @ r.transformation).cpu().numpy()):
                    refus_bas += 1
                    note(i, 'accel', 'position refusée : le bas ne colle pas avec l accéléromètre')
                    refuse = True
                else:
                    T = T @ r.transformation
            except Exception as err:
                rates += 1
                refuse = True
                if rates <= 2:
                    print("recalage impossible, image", i, ":", repr(err)[:300], flush=True)
        if refuse:
            # une image qu'on n'a pas su placer n'est PAS fondue dans le modèle : mieux vaut un trou qu'une salissure
            suite += 1
            if suite == 45 and perdu_a is None:
                perdu_a = i - 44                     # 1,5 seconde sans recalage : le suivi est perdu à partir d'ici
                note(i, 'perdu', 'suivi perdu depuis l image %d : recherche des repères' % perdu_a)
            poses.append(T.cpu().numpy()); etats.append(0)
            if i % 15 == 0:
                progression(etat="suivi perdu, recherche des repères" if suite >= 8 else "recalage et fusion", image=i + 1, images_par_seconde=round((i + 1) / (time.time() - t0), 1),
                            bonds_ignores=sauts, suivi_perdu_depuis_l_image=perdu_a, pertes_puis_reprises=reprises, images_reperes=len(reperes), positions_retrouvees=retrouvailles, essais_de_reperage=essais, images_sautees_pour_tenir_le_direct=sautees, debut_du_complement=debut_suite, complement_en_attente_d_accroche=attente, refus_par_l_accelerometre=refus_bas, derives_vues=derives, secondes_de_reperage=round(t_rep, 1))
            continue
        if suite >= 45:
            reprises.append([perdu_a, i, "repères" if retrouve else "seul"]); perdu_a = None
        bonnes = bonnes + 1 if suite == 0 else 0
        suite = 0
        poses.append(T.cpu().numpy()); etats.append(2 if retrouve else 1)   # 0 non placée, 1 suivie, 2 placée par les repères (rupture avant)
        modele.update_frame_pose(idm, T)
        modele.integrate(entree, 1000.0, dmax, 8.0)
        idm += 1                                     # numéro d'image du modèle : Open3D veut des numéros qui se suivent, sinon son rendu sort vide
        modele.synthesize_model_frame(rendu, 1000.0, 0.3, dmax, 8.0, False)
        if avec_reperes and bonnes >= 10 and bonnes % 20 == 10:
            ajouter_repere(i, p, T.cpu().numpy())        # image repère : seulement après 10 images bien suivies d'affilée
        if i % 15 == 0 or i == n - 1:
            p = poses[-1][:3, 3]
            progression(etat="recalage et fusion", image=i + 1, images_par_seconde=round((i + 1) / (time.time() - t0), 1),
                        recalages_impossibles=rates, bonds_ignores=sauts, images_trop_pauvres=faibles, suivi_perdu_depuis_l_image=perdu_a, pertes_puis_reprises=reprises, images_reperes=len(reperes), positions_retrouvees=retrouvailles, essais_de_reperage=essais, images_sautees_pour_tenir_le_direct=sautees, debut_du_complement=debut_suite, complement_en_attente_d_accroche=attente, refus_par_l_accelerometre=refus_bas, derives_vues=derives,
                        camera_m={"droite": round(float(p[0]), 2), "haut": round(float(-p[1]), 2), "devant": round(float(p[2]), 2)},
                        chemin_parcouru_m=round(float(sum(np.linalg.norm(poses[k][:3, 3] - poses[k - 1][:3, 3]) for k in range(1, len(poses)))), 2))

    print("bilan :", dict(images=n, placees=sum(1 for e in etats if e), recalages_impossibles=rates, bonds=sauts, trop_pauvres=faibles, refus_accelerometre=refus_bas, sautees=sautees), flush=True)
    progression(etat="extraction du nuage", image=n, recalages_impossibles=rates, bonds_ignores=sauts)
    direct(n, fini=True)
    nuage = modele.voxel_grid.extract_point_cloud(3.0, 8000000).to_legacy()
    o3d.io.write_point_cloud(os.path.join(dossier, nom + ".ply"), nuage)
    leger = nuage.voxel_down_sample(max(voxel * 1.5, 0.015))
    if len(leger.points) > 900000:
        leger = leger.random_down_sample(900000 / len(leger.points))
    xyz, rvb = np.asarray(leger.points), np.asarray(leger.colors)
    xyz = xyz * np.array([1, -1, 1])                                   # Open3D : y vers le bas ; la page : y vers le haut
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(dossier, nom + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    json.dump([p.tolist() for p in poses], open(os.path.join(dossier, ("trajectoire" if nom == "scan" else "trajectoire-" + nom) + ".json"), "w"))
    json.dump(etats, open(os.path.join(dossier, ("etats" if nom == "scan" else "etats-" + nom) + ".json"), "w"))
    # de quelle image vient chaque position : [nom du dossier du scan, numéro de l'image]. Le rejeu et l'éditeur en ont besoin
    # dès que le calcul n'a pas pris toutes les images (une sur deux) ou qu'il a enchaîné deux scans.
    json.dump([[os.path.basename(os.path.dirname(os.path.dirname(c))), int(os.path.basename(c)[:6])] for c in couleurs[:len(poses)]],
              open(os.path.join(dossier, ("images" if nom == "scan" else "images-" + nom) + ".json"), "w"))
    mini, maxi = xyz.min(0), xyz.max(0)
    progression(etat="terminé", image=n, duree_s=round(time.time() - t0, 1), images_par_seconde=round(n / (time.time() - t0), 1),
                recalages_impossibles=rates, bonds_ignores=sauts, images_trop_pauvres=faibles, suivi_perdu_depuis_l_image=perdu_a, pertes_puis_reprises=reprises, images_reperes=len(reperes), positions_retrouvees=retrouvailles, essais_de_reperage=essais, images_sautees_pour_tenir_le_direct=sautees, debut_du_complement=debut_suite, complement_en_attente_d_accroche=attente, refus_par_l_accelerometre=refus_bas, derives_vues=derives, points_complets=len(nuage.points), points_page=len(q),
                etendue_m={"largeur": round(float(maxi[0] - mini[0]), 2), "hauteur": round(float(maxi[1] - mini[1]), 2), "profondeur": round(float(maxi[2] - mini[2]), 2)},
                chemin_parcouru_m=round(float(sum(np.linalg.norm(poses[k][:3, 3] - poses[k - 1][:3, 3]) for k in range(1, len(poses)))), 2))
    print("terminé :", len(nuage.points), "points")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        try:
            json.dump({"etat": "erreur", "detail": repr(e)[:400]}, open(os.path.join(sys.argv[1], "progression.json"), "w"), ensure_ascii=False)
        finally:
            raise
