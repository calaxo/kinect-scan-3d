"""Applique les corrections faites à la main dans l'éditeur, puis refond le modèle (sans refaire le suivi).

    python refondre.py /scans/<dossier> [--nom fusion]

Lit    trajectoire<-nom>.json, etats<-nom>.json, images<-nom>.json, progression<-nom>.json   (le calcul d'origine, jamais modifié)
       edition<-nom>.json    la liste des corrections, dans l'ordre où elles ont été faites
Écrit  <nom>-edite.ply / .bin, trajectoire-<nom>-edite.json, etats-…, images-…, progression-…, et refonte<-nom>.json (avancement)

Deux corrections :
  « ecarter »  : les images de ces intervalles ne sont plus fondues dans le modèle.
  « deplacer » : les images de ces intervalles sont déplacées d'un bloc. Le déplacement vient des paires de points cliquées
                 (1 paire : décalage ; 2 : décalage + rotation autour de la verticale ; 3 ou plus : déplacement complet),
                 puis il est affiné en collant les surfaces (ICP) si ça ne le change que peu.
                 Aux bords de l'intervalle, la correction monte et redescend en douceur sur 2 secondes : une main ne se téléporte pas.
Les intervalles sont des numéros de position (ceux de la frise du rejeu). Les points sont dans le repère de la page (y vers le haut).
"""
import json, os, struct, sys, time
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.spatial.transform import Rotation as Rot, Slerp


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def rigide(src, dst, haut):
    """Déplacement (4x4) qui amène les points src sur dst. 1 paire : translation ; 2 : + rotation autour de la verticale ; 3+ : complet."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    G = np.identity(4)
    if len(src) == 1:
        G[:3, 3] = dst[0] - src[0]
        return G
    if len(src) == 2:
        a, b = src[1] - src[0], dst[1] - dst[0]
        a, b = a - haut * (a @ haut), b - haut * (b @ haut)          # on ne garde que la partie à plat
        if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
            R = np.identity(3)
        else:
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            angle = np.arctan2(np.cross(a, b) @ haut, a @ b)
            R = Rot.from_rotvec(haut * angle).as_matrix()
    else:
        ca, cb = src.mean(0), dst.mean(0)
        U, _, Vt = np.linalg.svd((src - ca).T @ (dst - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    G[:3, :3] = R
    G[:3, 3] = dst.mean(0) - R @ src.mean(0)
    return G


def partiel(G, w):
    """Le déplacement G appliqué à la proportion w (0 = rien, 1 = tout)."""
    if w >= 1:
        return G
    M = np.identity(4)
    M[:3, :3] = Slerp([0, 1], Rot.from_matrix([np.identity(3), G[:3, :3]]))([w]).as_matrix()[0]
    M[:3, 3] = G[:3, 3] * w
    return M


def lisser(poses, etats, seuil_m=0.15, seuil_deg=15.0, fenetre=150):
    """Une main ne se téléporte pas (idée de l'auteur). Entre deux positions voisines, un saut de plus de 15 cm ou 15 degrés
    est une correction brutale du calcul : soit il rattrape un glissement accumulé, soit il part sur une fausse position.
      - saut suivi peu après d'un saut qui ramène à peu près d'où l'on venait : c'était une excursion fausse, ses images sont écartées ;
      - sinon : la position d'après est la bonne, celles d'avant avaient glissé. Le saut est réparti en arrière, progressivement,
        sur les images qui le précèdent (au plus `fenetre` positions, ou jusqu'au saut précédent).
    Rend (nombre de sauts répartis, nombre d'excursions, nombre d'images écartées)."""
    n = len(poses)
    places = [i for i in range(n) if etats[i] > 0]
    sauts = []
    for a, b in zip(places, places[1:]):
        if b - a > 10:
            continue                                  # un trou long : la caméra a vraiment pu bouger, ce n'est pas un saut
        D = poses[b] @ np.linalg.inv(poses[a])
        dist = np.linalg.norm(poses[b][:3, 3] - poses[a][:3, 3])
        ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        if dist > seuil_m or ang > seuil_deg:
            sauts.append((a, b, dist))
    repartis = excursions = ecartees = 0
    k, dernier = 0, 0
    while k < len(sauts):
        a, b, dist = sauts[k]
        if k + 1 < len(sauts):
            a2, b2, _ = sauts[k + 1]
            if a2 - b <= 90 and np.linalg.norm(poses[b2][:3, 3] - poses[a][:3, 3]) < 0.5 * dist:
                for i in range(b, a2 + 1):
                    if etats[i] > 0:
                        etats[i] = 0; ecartees += 1
                excursions += 1; dernier = b2; k += 2
                continue
        G = poses[b] @ np.linalg.inv(poses[a])
        debut = max(dernier, a - fenetre)
        if a > debut:
            for i in range(debut, a + 1):
                if etats[i] > 0:
                    poses[i] = partiel(G, (i - debut) / (a - debut)) @ poses[i]
            repartis += 1
        dernier = b; k += 1
    return repartis, excursions, ecartees


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "scan"); suf = "" if nom == "scan" else "-" + nom
    f_av = os.path.join(d, "refonte" + suf + ".json"); t0 = time.time(); notes = []
    nb_ops = [0]                                     # nombre de corrections prises par ce recalcul (lu par l'éditeur)

    def avance(**k):
        k.update(heure=time.strftime("%H:%M:%S"), notes=notes, duree_s=round(time.time() - t0, 1), corrections=nb_ops[0])
        open(f_av, "w", encoding="utf-8").write(json.dumps(k, ensure_ascii=False))

    avance(etat="lecture")
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + suf + ".json")))]
    etats = json.load(open(os.path.join(d, "etats" + suf + ".json")))
    origine = json.load(open(os.path.join(d, "images" + suf + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + suf + ".json"), encoding="utf-8"))
    f_ed = os.path.join(d, "edition" + suf + ".json")
    ops = json.load(open(f_ed, encoding="utf-8")) if os.path.exists(f_ed) else []
    nb_ops[0] = len(ops)
    n = min(len(poses), len(origine), len(etats)); poses, etats = poses[:n], list(etats[:n])
    racine = os.path.dirname(d)
    S = np.diag([1.0, -1.0, 1.0])                    # repère de la page (y vers le haut) <-> repère du calcul (y vers le bas)
    # la verticale, d'après l'accéléromètre de la première image si on l'a, sinon l'axe y du calcul
    haut = np.array([0.0, -1.0, 0.0])
    f_acc = os.path.join(racine, origine[0][0], "accel.csv")
    if os.path.exists(f_acc):
        try:
            c = open(f_acc).readline().split(",")
            g = np.array([-float(c[2]), -float(c[3]), float(c[4])]); haut = -(poses[0][:3, :3] @ (g / np.linalg.norm(g)))
        except Exception:
            pass
    cadence = 30.0 * n / max(1, sum(1 for _ in origine)) if False else None
    rampe = 30                                        # positions sur lesquelles la correction monte ou redescend (≈ 2 s)

    modif = False
    for k, op in enumerate(ops):
        ints = [[max(0, int(a)), min(n - 1, int(b))] for a, b in op.get("intervalles", [])]
        if op.get("type") == "lisser":
            r = e = im = 0
            for _ in range(5):                        # un passage peut laisser un saut à la jonction de deux corrections : on repasse
                r1, e1, im1 = lisser(poses, etats)
                r, e, im = r + r1, e + e1, im + im1
                if r1 + e1 == 0:
                    break
            op["detail"] = "%d saut(s) réparti(s) en arrière, %d excursion(s) fausse(s) écartée(s) (%d images)" % (r, e, im); modif = True
            notes.append("correction %d : téléportations lissées, %s" % (k + 1, op["detail"]))
        elif op.get("type") == "ecarter":
            for a, b in ints:
                for i in range(a, b + 1):
                    etats[i] = 0
            notes.append("correction %d : %d intervalle(s) écarté(s)" % (k + 1, len(ints)))
        elif op.get("type") == "deplacer":
            if "G" not in op and "G_page" in op:
                # déplacement posé à la main dans l'éditeur, donné dans le repère de la page : on le ramène dans celui du calcul
                S4 = np.diag([1.0, -1.0, 1.0, 1.0])
                op["G"] = (S4 @ np.array(op["G_page"]).reshape(4, 4) @ S4).tolist(); modif = True
            if "G" not in op:
                src = np.array(op["paires_de"]) @ S; dst = np.array(op["paires_vers"]) @ S
                G = rigide(src, dst, haut)
                detail = "%d paire(s) : décalage de %.0f cm" % (len(src), np.linalg.norm(G[:3, 3] if len(src) == 1 else (G[:3, :3] @ src.mean(0) + G[:3, 3] - src.mean(0))) * 100)
                # affinage : on colle l'échantillon de la sélection, une fois déplacé, sur le reste du modèle
                try:
                    ech = np.array(op.get("echantillon", [])) @ S
                    courant = os.path.join(d, nom + "-edite.ply"); courant = courant if os.path.exists(courant) else os.path.join(d, nom + ".ply")
                    if len(ech) >= 200 and os.path.exists(courant):
                        cible = o3d.io.read_point_cloud(courant).voxel_down_sample(0.03)
                        arbre = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ech)))
                        garde = [i for i, p in enumerate(np.asarray(cible.points)) if arbre.search_radius_vector_3d(p, 0.05)[0] == 0]
                        cible = cible.select_by_index(garde)          # le modèle SANS la zone sélectionnée (sinon elle se colle sur elle-même)
                        cible.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.12, 30))
                        source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ech))
                        r = o3d.pipelines.registration.registration_icp(source, cible, 0.10, G, o3d.pipelines.registration.TransformationEstimationPointToPlane())
                        D = r.transformation @ np.linalg.inv(G)
                        ecart_cm = np.linalg.norm((r.transformation[:3, :3] @ ech.mean(0) + r.transformation[:3, 3]) - (G[:3, :3] @ ech.mean(0) + G[:3, 3])) * 100
                        angle = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
                        if r.fitness > 0.3 and ecart_cm < 15 and angle < 8:
                            G = np.array(r.transformation); detail += ", affiné par les surfaces (%.0f cm, %.1f°, %.0f %% des points collés)" % (ecart_cm, angle, r.fitness * 100)
                        else:
                            detail += ", affinage refusé (il demandait %.0f cm et %.1f°, %.0f %% collés)" % (ecart_cm, angle, r.fitness * 100)
                except Exception as e:
                    detail += ", affinage impossible (%s)" % repr(e)[:80]
                op["G"], op["detail"] = G.tolist(), detail; modif = True
            G = np.array(op["G"])
            poids = np.zeros(n)
            for a, b in ints:
                for i in range(max(0, a - rampe), min(n, b + rampe + 1)):
                    w = 1.0 if a <= i <= b else (1 - (a - i) / rampe if i < a else 1 - (i - b) / rampe)
                    poids[i] = max(poids[i], w)
            for i in np.nonzero(poids > 0)[0]:
                poses[i] = partiel(G, float(poids[i])) @ poses[i]
            notes.append("correction %d : %d intervalle(s) déplacé(s), %s" % (k + 1, len(ints), op.get("detail", "")))
    if modif:
        open(f_ed, "w", encoding="utf-8").write(json.dumps(ops, ensure_ascii=False))

    # --- refonte ---
    voxel, dmax = float(prog.get("voxel_m", 0.01)), 3.5
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    intr = o3c.Tensor(np.array([[K[0], 0, K[6]], [0, K[4], K[7]], [0, 0, 1]], dtype=np.float64))
    appareil = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    # Mémoire : Open3D réserve d'un bloc de quoi loger tous les cubes prévus. En nombres à virgule partout et 80 000 blocs, ça fait
    # 6,5 Go dès le départ, et le doublement suivant ne tient plus dans 8 Go (calculs figés). Poids et couleur sur 16 bits
    # et 50 000 blocs : 2,4 Go au départ, 4,9 Go après un doublement.
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.uint16, o3c.uint16), ((1), (1), (3)), voxel, 16, 50000, appareil)
    fondues = 0
    for i in range(n):
        if etats[i] == 0:
            continue
        base = os.path.join(racine, origine[i][0])
        prof = o3d.t.io.read_image(os.path.join(base, "depth", "%06d.png" % origine[i][1])).to(appareil)
        coul = o3d.t.io.read_image(os.path.join(base, "color", "%06d.jpg" % origine[i][1])).to(appareil)
        ext = o3c.Tensor(np.linalg.inv(poses[i]))
        vbg.integrate(vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, dmax), prof, coul, intr, intr, ext, 1000.0, dmax)
        fondues += 1
        if i % 300 == 0:
            avance(etat="refonte", image=i, total=n)
    avance(etat="extraction", image=n, total=n)
    nuage = vbg.extract_point_cloud(3.0, 8000000).to_legacy()
    sortie = nom + "-edite"
    o3d.io.write_point_cloud(os.path.join(d, sortie + ".ply"), nuage)
    leger = nuage.voxel_down_sample(max(voxel * 1.5, 0.015))
    if len(leger.points) > 900000:
        leger = leger.voxel_down_sample(max(voxel * 2.2, 0.022))
    xyz, rvb = np.asarray(leger.points) * np.array([1, -1, 1]), np.asarray(leger.colors)
    if rvb.size and rvb.max() > 1.5:
        rvb = rvb / 255.0                         # selon le format de stockage, Open3D rend la couleur sur 0-255 ou sur 0-1
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(d, sortie + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    # une image écartée n'a plus de position à elle : elle prend celle de la dernière image placée (sinon le trajet affiché
    # fait des allers-retours vers d'anciennes positions qui ne servent plus à rien)
    derniere = poses[0]
    for i in range(n):
        if etats[i] > 0:
            derniere = poses[i]
        else:
            poses[i] = derniere
    json.dump([p.tolist() for p in poses], open(os.path.join(d, "trajectoire-" + sortie + ".json"), "w"))
    json.dump(etats, open(os.path.join(d, "etats-" + sortie + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images-" + sortie + ".json"), "w"))
    p2 = dict(prog); p2.update(etat="terminé", corrections=len(ops), points_complets=len(nuage.points), points_page=len(q))
    open(os.path.join(d, "progression-" + sortie + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    avance(etat="fabrication du rejeu", image=n, total=n, images_fondues=fondues, points=len(q))
    print("refonte :", fondues, "images,", len(q), "points ;", " | ".join(notes))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        d = sys.argv[1].rstrip("/"); nom = arg("--nom", "scan"); suf = "" if nom == "scan" else "-" + nom
        open(os.path.join(d, "refonte" + suf + ".json"), "w", encoding="utf-8").write(json.dumps({"etat": "erreur", "detail": repr(e)[:400]}, ensure_ascii=False))
        raise
