"""Scan « statique » : la Kinect ne bouge pas, la personne tourne sur elle-même devant elle (scan d'un corps, d'un objet
sur un tabouret tournant…). Reconstruit à haute résolution, avec toutes les images et tous les points.

    python statique.py /scans/<dossier_statique> [--voxel 0.004] [--nom statique]

Le dossier contient, comme un scan normal, color/, depth/, intrinsic.json, et boite.json : la boîte qui délimite ce qu'on
garde, réglée sur la page /statique (repère de la Kinect redressé de son inclinaison : x à droite, y en haut, z devant,
en mètres ; et l'angle d'inclinaison au moment du réglage). Tout ce qui est hors de la boîte (l'appartement, le sol) est
effacé de chaque image avant le calcul : seul le sujet reste, et c'est lui que le suivi recale image après image. Une
personne qui tourne devant une caméra fixe, c'est pour le calcul la même chose qu'une caméra qui tourne autour d'elle.

Écrit <nom>.ply (complet), <nom>.bin (page), trajectoire-<nom>.json, etats-…, images-…, progression-<nom>.json, et
progression.json (lu par le service).
"""
import glob, json, os, struct, sys, time
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.spatial.transform import Rotation as Rot, Slerp


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    dossier = sys.argv[1].rstrip("/")
    voxel, nom = arg("--voxel", 0.004), arg("--nom", "statique", str)
    couleurs = sorted(glob.glob(os.path.join(dossier, "color", "*.jpg")))
    profs = sorted(glob.glob(os.path.join(dossier, "depth", "*.png")))
    n = min(len(couleurs), len(profs))
    # --couper-fin S : ignorer les S dernières secondes (le temps de courir arrêter l'enregistrement), 30 images par seconde
    coupe = int(round(arg("--couper-fin", 0.0) * 30))
    if coupe:
        n = max(1, n - coupe)
    b = json.load(open(os.path.join(dossier, "boite.json"), encoding="utf-8"))
    K = json.load(open(os.path.join(dossier, "intrinsic.json")))["intrinsic_matrix"]
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    intr = o3c.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64))
    app = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    dmax = float(b["zmax"]) + 0.3
    t0 = time.time()

    def progression(**k):
        k.update(dossier=os.path.basename(dossier), mode="statique", images_total=n, voxel_m=voxel, heure=time.strftime("%H:%M:%S"))
        texte = json.dumps(k, ensure_ascii=False)
        for f in ("progression-" + nom + ".json", "progression.json"):
            for _ in range(4):
                try:
                    open(os.path.join(dossier, f), "w", encoding="utf-8").write(texte); break
                except OSError:
                    time.sleep(0.05)

    # masque de la boîte, dans le repère redressé de la page (y en haut), calculé pour chaque pixel à partir de sa profondeur
    uu, vv = np.meshgrid(np.arange(640), np.arange(480))
    a = np.radians(float(b.get("angle", 0.0)))

    # décor vide (idée de l'auteur) : fond.png capturé sans le sujet ; on ne garde que ce qui est plus proche que lui de 4 cm.
    # Sans fond capturé, --fond-auto l'estime : pour chaque pixel, la profondeur la plus lointaine vue pendant le scan
    # (un meuble est toujours à la même distance ; le sujet, qui tourne, laisse voir plus loin à ses bords).
    fond = None
    f_fond = os.path.join(dossier, "fond.png")
    if os.path.exists(f_fond):
        fond = np.asarray(o3d.io.read_image(f_fond)).astype(np.int32)
    elif "--fond-auto" in sys.argv:
        fond = np.stack([np.asarray(o3d.io.read_image(profs[i])) for i in range(0, n, 5)]).astype(np.int32).max(0)
    print("fond :", "capturé à vide" if os.path.exists(f_fond) else ("estimé (max)" if fond is not None else "aucun"), flush=True)

    def masquer(p):
        z = p.astype(np.float64) / 1000.0
        x = (uu - cx) * z / fx
        y = -(vv - cy) * z / fy
        if abs(a) > 1e-3:
            y, z2 = y * np.cos(a) + z * np.sin(a), -y * np.sin(a) + z * np.cos(a)
        else:
            z2 = z
        garde = (p > 0) & ((fond is None) | (fond == 0) | (p.astype(np.int32) < (fond if fond is not None else 0) - 40)) & (x >= b["xmin"]) & (x <= b["xmax"]) & (y >= b["ymin"]) & (y <= b["ymax"]) & (z2 >= b["zmin"]) & (z2 <= b["zmax"])
        q = p.copy(); q[~garde] = 0
        return q, float(garde.mean())

    progression(etat="démarrage", image=0)
    T = o3c.Tensor(np.identity(4))
    modele = o3d.t.pipelines.slam.Model(voxel, 16, 40000, T, app)
    entree = o3d.t.pipelines.slam.Frame(480, 640, intr, app)
    rendu = o3d.t.pipelines.slam.Frame(480, 640, intr, app)
    poses, etats, idm, refus, vides, refus_saut, refus_erreur, dernier_place = [], [], 0, 0, 0, 0, 0, 0
    # Orbite (demande de l'auteur) : le sujet tourne sur place, donc la « caméra » ne peut que tourner autour d'un axe
    # vertical passant par lui, toujours dans le même plan. On ne garde du recalage que cet angle-là : plus de décalage, de
    # montée ni de bascule possibles. Verticale dans le repère de la caméra (y vers le bas) d'après l'inclinaison relevée ;
    # axe : centre (x, z) des points du sujet de la première image utile. --libre : sans cette contrainte.
    orbite = "--libre" not in sys.argv
    haut = np.array([0.0, -np.cos(a), np.sin(a)])
    axe_c, theta = None, 0.0
    thetas = {}

    souple = arg("--souple", 0.0)            # 0 = mouvement strictement à plat ; 0,3 = on laisse 30 % du mouvement libre

    def a_plat(Tc, d, th_avant):
        """Pose Tc·d ramenée à un mouvement à plat (rotation autour de la verticale + déplacement horizontal) ; rend (pose, angle)."""
        u_loc = Tc[:3, :3].T @ haut
        th = th_avant + float(Rot.from_matrix(d[:3, :3]).as_rotvec() @ u_loc)
        Tn = Tc @ d
        tn = Tn[:3, 3] - haut * float(Tn[:3, 3] @ haut)
        M = np.identity(4); M[:3, :3] = Rot.from_rotvec(haut * th).as_matrix(); M[:3, 3] = tn
        if souple > 0:
            Rm = Rot.from_matrix(np.stack([M[:3, :3], Tn[:3, :3]]))
            M[:3, :3] = Slerp([0, 1], Rm)([souple]).as_matrix()[0]
            M[:3, 3] = (1 - souple) * M[:3, 3] + souple * Tn[:3, 3]
        return M, th

    def pose_orbite(th):
        R = Rot.from_rotvec(haut * th).as_matrix()
        M = np.identity(4); M[:3, :3] = R; M[:3, 3] = axe_c - R @ axe_c
        return M
    for i in range(n):
        p = np.asarray(o3d.io.read_image(profs[i]))
        q, part = masquer(p)
        if part < 0.01:                                # sujet sorti de la boîte (ou pas encore entré)
            vides += 1
            poses.append(T.cpu().numpy()); etats.append(0); continue
        if orbite and axe_c is None:
            vq, uq = np.nonzero(q)
            zq = q[vq, uq] / 1000.0
            P = np.stack([(uq - cx) * zq / fx, (vq - cy) * zq / fy, zq], 1)
            axe_c = np.median(P, 0)
            # le centre de rotation est au milieu du corps, pas sur sa face avant : on recule d'environ 12 cm le long de la vue
            axe_c = axe_c + np.array([0, 0, 0.12])
        entree.set_data_from_image("depth", o3d.t.geometry.Image(o3c.Tensor(q)).to(app))
        entree.set_data_from_image("color", o3d.t.io.read_image(couleurs[i]).to(app))
        if idm > 0:
            # écart permis : grandit avec le nombre d'images depuis la dernière placée (sinon, après un refus, le sujet a déjà
            # trop tourné pour la suivante et tout est refusé jusqu'au bout : vu, 753 images refusées sur 905)
            k = min(i - dernier_place, 15)
            try:
                r = modele.track_frame_to_model(entree, rendu, 1000.0, dmax, 0.05)
                d = r.transformation.cpu().numpy()
                ang = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
                if (not orbite and np.linalg.norm(d[:3, 3]) > 0.04 * k + 0.02) or ang > 6 * k + 4:
                    refus += 1; refus_saut += 1; poses.append(T.cpu().numpy()); etats.append(0); continue
                if orbite:
                    # mouvement à plat : rotation autour de la verticale seulement, et déplacement dans le plan horizontal de
                    # départ (la hauteur ne bouge pas). Un axe fixe imposé (pose_orbite) était trop strict : le sujet n'est pas
                    # pile sur l'axe deviné, et le calcul compensait en tournant trop (4,3 tours comptés pour environ 2 faits).
                    M, theta = a_plat(T.cpu().numpy(), d, theta)
                    thetas[i] = theta
                    T = o3c.Tensor(M)
                else:
                    T = T @ r.transformation
            except Exception as err:
                refus += 1; refus_erreur += 1
                if refus_erreur <= 2:
                    print("recalage impossible, image", i, ":", repr(err)[:200], flush=True)
                poses.append(T.cpu().numpy()); etats.append(0); continue
        dernier_place = i
        modele.update_frame_pose(idm, T)
        modele.integrate(entree, 1000.0, dmax, 8.0)
        modele.synthesize_model_frame(rendu, 1000.0, 0.2, dmax, 8.0, False)
        idm += 1
        poses.append(T.cpu().numpy()); etats.append(1)
        if i % 30 == 0:
            # angle parcouru autour du sujet (la caméra « tourne » autour de lui) : un tour complet = 360°
            R = poses[-1][:3, :3]
            progression(etat="recalage et fusion", image=i + 1, images_par_seconde=round((i + 1) / (time.time() - t0), 1), refus=refus, images_vides=vides,
                        rotation_deg=round(float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))), 0))
    # Deuxième passe (--passes 2) : chaque image placée est recalée à nouveau contre le modèle COMPLET du premier passage
    # (plus juste que le modèle en cours de construction), toujours à plat, puis fondue dans un modèle neuf.
    if arg("--passes", 1, int) >= 2:
        progression(etat="deuxième passe", image=0)
        ref, ir = modele, idm + 10
        modele = o3d.t.pipelines.slam.Model(voxel, 16, 40000, o3c.Tensor(np.identity(4)), app)
        rendu2 = o3d.t.pipelines.slam.Frame(480, 640, intr, app)
        idm2, bouges = 0, []
        for i in range(n):
            if etats[i] == 0:
                continue
            q, part = masquer(np.asarray(o3d.io.read_image(profs[i])))
            entree.set_data_from_image("depth", o3d.t.geometry.Image(o3c.Tensor(q)).to(app))
            entree.set_data_from_image("color", o3d.t.io.read_image(couleurs[i]).to(app))
            T0 = poses[i]
            ref.update_frame_pose(ir, o3c.Tensor(T0)); ref.synthesize_model_frame(rendu2, 1000.0, 0.2, dmax, 8.0, False); ir += 1
            try:
                d = ref.track_frame_to_model(entree, rendu2, 1000.0, dmax, 0.03).transformation.cpu().numpy()
                ang = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
                if ang < 5 and np.linalg.norm(d[:3, 3]) < 0.05:
                    th0 = thetas.get(i, float(Rot.from_matrix(T0[:3, :3]).as_rotvec() @ haut))
                    M, _ = a_plat(T0, d, th0) if orbite else (T0 @ d, 0)
                    bouges.append(np.linalg.norm(M[:3, 3] - T0[:3, 3])); poses[i] = M
            except Exception:
                pass
            modele.update_frame_pose(idm2, o3c.Tensor(poses[i])); modele.integrate(entree, 1000.0, dmax, 8.0); idm2 += 1
            if i % 60 == 0:
                progression(etat="deuxième passe", image=i + 1)
        print("deuxième passe :", idm2, "images, déplacement médian %.1f mm" % (np.median(bouges) * 1000 if bouges else 0), flush=True)
    progression(etat="extraction du nuage", image=n, refus=refus)
    nuage = modele.voxel_grid.extract_point_cloud(3.0, 8000000).to_legacy()
    o3d.io.write_point_cloud(os.path.join(dossier, nom + ".ply"), nuage)
    # surfaces en triangles tirées du même volume (il ne contient que le sujet) : modes Lignes / Solide / Solide lissé du rejeu
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import maillage
        progression(etat="surfaces en triangles", image=n)
        for lisse in (False, True):
            maillage.ecrire(modele.voxel_grid.extract_triangle_mesh(3.0).to_legacy(), os.path.join(dossier, nom), 400000, lisse)
    except Exception as e:
        print("surfaces impossibles :", repr(e)[:200], flush=True)
    leger = nuage if len(nuage.points) <= 900000 else nuage.random_down_sample(900000 / len(nuage.points))
    xyz, rvb = np.asarray(leger.points) * np.array([1, -1, 1]), np.asarray(leger.colors)
    if rvb.size and rvb.max() > 1.5:
        rvb = rvb / 255.0
    qq = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(dossier, nom + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(qq), 1) + qq.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    json.dump([p_.tolist() for p_ in poses], open(os.path.join(dossier, "trajectoire-" + nom + ".json"), "w"))
    json.dump(etats, open(os.path.join(dossier, "etats-" + nom + ".json"), "w"))
    json.dump([[os.path.basename(dossier), int(os.path.basename(c)[:6])] for c in couleurs[:len(poses)]], open(os.path.join(dossier, "images-" + nom + ".json"), "w"))
    tours = 0.0
    for k in range(1, len(poses)):
        D = np.linalg.inv(poses[k - 1]) @ poses[k]
        tours += abs(np.degrees(np.arctan2(D[0, 2], D[2, 2])))
    progression(etat="terminé", image=n, duree_s=round(time.time() - t0, 1), images_fondues=idm, refus=refus, refus_saut=refus_saut, refus_erreur=refus_erreur, images_vides=vides,
                points_complets=len(nuage.points), points_page=len(qq), tours_estimes=round(tours / 360, 2))
    print("terminé :", idm, "images fondues sur", n, "|", len(nuage.points), "points |", round(tours / 360, 2), "tours", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        open(os.path.join(sys.argv[1].rstrip("/"), "progression.json"), "w", encoding="utf-8").write(json.dumps({"etat": "erreur", "detail": repr(e)[:400]}, ensure_ascii=False))
        raise
