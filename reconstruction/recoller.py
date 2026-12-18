"""Recolle un scan d'un seul bloc : corrige TOUTE la trajectoire, puis refond le modèle une seule fois.

À lancer après reconstruire.py --sans-derive (qui écrit trajectoire.json et etats.json). Dans le conteneur « kinect-o3d » :

    python recoller.py /scans/<dossier> [--noeud 15] [--voxel 0.01] [--max 3.5]

Pourquoi : reconstruire.py corrige le glissement en cours de route, mais ce qui a été fondu de travers avant la
correction reste dans le modèle (murs et meubles en double). Ici :
  1. un nœud toutes les 15 images ; entre deux nœuds voisins, le déplacement mesuré par le suivi (fiable à court terme) ;
  2. entre deux nœuds éloignés dans le temps qui voient la même chose, le déplacement mesuré directement par les
     points remarquables des deux images (ORB + profondeur, PnP + RANSAC) : c'est une « boucle » ;
  3. optimisation du graphe (Open3D) : toutes les positions sont ajustées ensemble pour respecter au mieux les deux ;
  4. les images sont refondues une seule fois, à leur position corrigée.
Écrit scan.ply, scan.bin, trajectoire-recollee.json, recollage.json (bilan).
"""
import glob, json, os, struct, sys, time
import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def angle_deg(M):
    return float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))))


def main():
    dossier = sys.argv[1]
    pas_noeud, voxel, dmax = arg("--noeud", 15, int), arg("--voxel", 0.01), arg("--max", 3.5)
    couleurs = sorted(glob.glob(os.path.join(dossier, "color", "*.jpg")))
    profs = sorted(glob.glob(os.path.join(dossier, "depth", "*.png")))
    poses = [np.array(p) for p in json.load(open(os.path.join(dossier, "trajectoire.json")))]
    etats = json.load(open(os.path.join(dossier, "etats.json")))
    n = len(poses)
    K = json.load(open(os.path.join(dossier, "intrinsic.json")))["intrinsic_matrix"]
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    Kcv = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    t0 = time.time()
    ecart_min, nb_min, nom = arg('--ecart', 20, int), arg('--concordants', 80, int), arg('--nom', 'scan', str)
    bulle = arg('--bulle', 0.0)        # poids du rappel vers la position de départ (0 = pas de bulle) ; à mettre si le scan a été fait en tournant sur place
    # une boucle relie deux nœuds éloignés dans le temps (20 nœuds) : entre voisins, le suivi est plus précis que les points remarquables

    # --- tronçons : suites d'images placées sans rupture ---
    troncon, t = [-1] * n, -1
    for i in range(n):
        if etats[i] == 0:
            continue
        if etats[i] == 2 or i == 0 or etats[i - 1] == 0 and all(e == 0 for e in etats[max(0, i - 8):i]):
            t += 1                                   # rupture : placée par les repères, ou après un trou de 8 images
        elif t < 0:
            t = 0
        troncon[i] = t

    # --- nœuds ---
    noeuds, dernier = [], {}
    for i in range(n):
        if troncon[i] < 0:
            continue
        if troncon[i] not in dernier or i - dernier[troncon[i]] >= pas_noeud:
            noeuds.append(i); dernier[troncon[i]] = i
    print(len(noeuds), "noeuds,", t + 1, "troncons", flush=True)

    orb, apparieur = cv2.ORB_create(1200), cv2.BFMatcher(cv2.NORM_HAMMING)
    donnees = []
    for i in noeuds:
        gris = cv2.imread(couleurs[i], cv2.IMREAD_GRAYSCALE)
        p = cv2.imread(profs[i], cv2.IMREAD_UNCHANGED)
        kp, desc = orb.detectAndCompute(gris, None)
        if desc is None:
            donnees.append(None); continue
        uv = np.array([k.pt for k in kp], dtype=np.float64)
        z = p[np.clip(uv[:, 1].round().astype(int), 0, 479), np.clip(uv[:, 0].round().astype(int), 0, 639)] / 1000.0
        ok = (z > 0.4) & (z < dmax + 1.0)
        cam = np.stack([(uv[:, 0] - cx) * z / fx, (uv[:, 1] - cy) * z / fy, z], 1)
        donnees.append((uv, desc, cam, ok))

    # --- boucles : déplacement direct entre deux nœuds qui voient la même chose ---
    boucles = []
    for a in range(len(noeuds)):
        if donnees[a] is None:
            continue
        uva, da, _, _ = donnees[a]
        for b in range(a - ecart_min + 1):
            if donnees[b] is None:
                continue
            _, db, camb, okb = donnees[b]
            paires = apparieur.knnMatch(da, db, k=2)
            bons = [x[0] for x in paires if len(x) == 2 and x[0].distance < 0.75 * x[1].distance and okb[x[0].trainIdx]]
            if len(bons) < 45:
                continue
            obj = np.array([camb[m.trainIdx] for m in bons]); img = np.array([uva[m.queryIdx] for m in bons])
            ok, rvec, tvec, dedans = cv2.solvePnPRansac(obj, img, Kcv, None, iterationsCount=300, reprojectionError=2.5)
            if not ok or dedans is None or len(dedans) < nb_min:
                continue
            # les points concordants doivent couvrir l'image (sinon une rayure de rideau suffit à tromper)
            pts = img[dedans.ravel()]
            if pts[:, 0].std() < 60 or pts[:, 1].std() < 35:
                continue
            M = np.identity(4); M[:3, :3], M[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()      # points caméra b -> caméra a
            if np.linalg.norm(M[:3, 3]) > 2.5:
                continue
            # affinage en 3D : les mêmes points, vus avec leur profondeur dans les DEUX images (plus précis en distance que la seule image)
            ia = np.array([bons[j].queryIdx for j in dedans.ravel()]); ib = np.array([bons[j].trainIdx for j in dedans.ravel()])
            deux = donnees[a][3][ia]
            A, B = donnees[a][2][ia][deux], camb[ib][deux]
            if len(A) >= 40:
                for _ in range(2):
                    ca, cb = A.mean(0), B.mean(0)
                    U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca))
                    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
                    tr = ca - R @ cb
                    err = np.linalg.norm((B @ R.T + tr) - A, axis=1)
                    bon = err < max(0.05, np.median(err) * 2)
                    if bon.sum() < 30:
                        break
                    A, B = A[bon], B[bon]
                else:
                    M = np.identity(4); M[:3, :3], M[:3, 3] = R, tr
            boucles.append((b, a, M, len(dedans)))
        if a % 40 == 0:
            print("boucles : noeud", a, "/", len(noeuds), "->", len(boucles), round(time.time() - t0), "s", flush=True)

    # --- graphe ---
    reg = o3d.pipelines.registration
    g = reg.PoseGraph()
    for i in noeuds:
        g.nodes.append(reg.PoseGraphNode(poses[i].copy()))
    liens = [[] for _ in noeuds]
    for k in range(1, len(noeuds)):
        if troncon[noeuds[k]] == troncon[noeuds[k - 1]]:
            M = np.linalg.inv(poses[noeuds[k]]) @ poses[noeuds[k - 1]]
            g.edges.append(reg.PoseGraphEdge(k - 1, k, M, np.identity(6) * 2000, uncertain=False))
            liens[k].append(k - 1); liens[k - 1].append(k)
        elif bulle:
            # rupture du suivi : lien faible avec la position d'origine, juste pour ne perdre aucun morceau du scan
            M = np.linalg.inv(poses[noeuds[k]]) @ poses[noeuds[k - 1]]
            g.edges.append(reg.PoseGraphEdge(k - 1, k, M, np.identity(6) * 10, uncertain=False))
            liens[k].append(k - 1); liens[k - 1].append(k)
    if bulle:
        # « bulle » : la personne a tourné sur elle-même sans se déplacer. Chaque position est rappelée (faiblement) vers celle
        # du départ : poids nul sur l'orientation, poids `bulle` sur la position. Empêche de glisser le long du plafond ou du sol.
        poids = np.diag([0, 0, 0, bulle, bulle, bulle]).astype(float)
        for k in range(1, len(noeuds)):
            M = np.linalg.inv(poses[noeuds[0]]) @ poses[noeuds[k]]
            M[:3, 3] = 0
            g.edges.append(reg.PoseGraphEdge(k, 0, M, poids, uncertain=False))
    for b, a, M, nb in boucles:
        g.edges.append(reg.PoseGraphEdge(b, a, M, np.identity(6) * min(nb, 300) / 3, uncertain=True))
        liens[a].append(b); liens[b].append(a)
    # nœuds reliés au départ (les autres n'ont aucune position fiable : on ne les fond pas)
    relie, pile = {0}, [0]
    while pile:
        for v in liens[pile.pop()]:
            if v not in relie:
                relie.add(v); pile.append(v)
    # Open3D refuse un graphe en plusieurs morceaux : on n'optimise que le morceau relié au départ
    ordre = sorted(relie); rang = {k: r for r, k in enumerate(ordre)}
    g2 = reg.PoseGraph()
    for k in ordre:
        g2.nodes.append(g.nodes[k])
    for e in g.edges:
        if e.source_node_id in rang and e.target_node_id in rang:
            g2.edges.append(reg.PoseGraphEdge(rang[e.source_node_id], rang[e.target_node_id], e.transformation, e.information, e.uncertain))
    opt = reg.GlobalOptimizationOption(max_correspondence_distance=0.05, edge_prune_threshold=0.25, preference_loop_closure=1.0, reference_node=0)
    reg.global_optimization(g2, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(), opt)
    nouvelles = [poses[i].copy() for i in noeuds]
    for k in ordre:
        nouvelles[k] = np.asarray(g2.nodes[rang[k]].pose)
    g = g2
    gardees = sum(1 for e in g.edges if e.uncertain)
    deplacement = [float(np.linalg.norm(nouvelles[k][:3, 3] - poses[noeuds[k]][:3, 3])) for k in range(len(noeuds))]
    print("optimise :", len(boucles), "boucles trouvees,", gardees, "gardees ; correction max", round(max(deplacement), 2), "m", flush=True)

    # --- position corrigée de chaque image : celle du nœud le plus proche du même tronçon, + le déplacement suivi ---
    finales = [None] * n
    par_troncon = {}
    for k, i in enumerate(noeuds):
        if k in relie:
            par_troncon.setdefault(troncon[i], []).append(k)
    for i in range(n):
        ks = par_troncon.get(troncon[i]) if troncon[i] >= 0 else None
        if not ks:
            continue
        k = min(ks, key=lambda q: abs(noeuds[q] - i))
        finales[i] = nouvelles[k] @ np.linalg.inv(poses[noeuds[k]]) @ poses[i]

    # --- fusion unique ---
    appareil = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    intr = o3c.Tensor(Kcv)
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32), ((1), (1), (3)), voxel, 16, 80000, appareil)
    fondues = 0
    for i in range(n):
        if finales[i] is None:
            continue
        prof = o3d.t.io.read_image(profs[i]).to(appareil)
        coul = o3d.t.io.read_image(couleurs[i]).to(appareil)
        ext = o3c.Tensor(np.linalg.inv(finales[i]))
        blocs = vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, dmax)
        vbg.integrate(blocs, prof, coul, intr, intr, ext, 1000.0, dmax)
        fondues += 1
        if i % 500 == 0:
            print("fusion", i, "/", n, flush=True)
    nuage = vbg.extract_point_cloud(arg("--poids", 3.0), 8000000).to_legacy()
    o3d.io.write_point_cloud(os.path.join(dossier, nom + ".ply"), nuage)
    leger = nuage.voxel_down_sample(max(voxel * 1.5, 0.015))
    if len(leger.points) > 900000:
        leger = leger.random_down_sample(900000 / len(leger.points))
    xyz, rvb = np.asarray(leger.points) * np.array([1, -1, 1]), np.asarray(leger.colors)
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(dossier, nom + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    json.dump([None if p is None else p.tolist() for p in finales], open(os.path.join(dossier, "trajectoire-" + nom + ".json"), "w"))
    bilan = dict(noeuds=len(noeuds), troncons=t + 1, noeuds_relies=len(relie), boucles_trouvees=len(boucles), boucles_gardees=gardees,
                 correction_max_m=round(max(deplacement), 2), correction_moyenne_m=round(float(np.mean(deplacement)), 2),
                 images_fondues=fondues, images_total=n, points_complets=len(nuage.points), points_page=len(q), duree_s=round(time.time() - t0, 1))
    json.dump(bilan, open(os.path.join(dossier, "recollage-" + nom + ".json"), "w"), ensure_ascii=False)
    print(bilan)


if __name__ == "__main__":
    main()
