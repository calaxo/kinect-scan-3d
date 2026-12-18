"""Corrige la trajectoire d'un scan en se servant du ruban de LED rouge et vert comme d'une règle graduée.

À lancer après reconstruire.py (il lit trajectoire.json et etats.json). Dans le conteneur « kinect-o3d » :

    python ruban.py /scans/<dossier> [--nom ruban] [--voxel 0.01] [--max 3.5]

Principe (idée de l'auteur) : le ruban du haut affiche un motif rouge/vert sans répétition.
  1. dans chaque image, les points très saturés rouges ou verts sont pris pour du ruban ; la profondeur donne leur position 3D ;
  2. images lues dans l'ordre : la première fois qu'un bout de ruban est vu, il est ajouté à la carte du ruban ;
  3. quand une image revoit un bout déjà dans la carte, on mesure le décalage (rouge sur rouge, vert sur vert) et on
     déplace l'image d'autant (translation seule : l'orientation vient du suivi, contrôlée par l'accéléromètre) ;
  4. le décalage est gardé pour les images suivantes qui ne voient pas le ruban, jusqu'à la prochaine rupture du suivi ;
  5. toutes les images sont refondues une seule fois à leur position corrigée.
Écrit <nom>.ply, <nom>.bin, trajectoire-<nom>.json, ruban-<nom>.json (bilan).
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
    nom, voxel, dmax = arg("--nom", "ruban", str), arg("--voxel", 0.01), arg("--max", 3.5)
    couleurs = sorted(glob.glob(os.path.join(dossier, "color", "*.jpg")))
    profs = sorted(glob.glob(os.path.join(dossier, "depth", "*.png")))
    poses = [np.array(p) for p in json.load(open(os.path.join(dossier, "trajectoire.json")))]
    etats = json.load(open(os.path.join(dossier, "etats.json")))
    n = len(poses)
    K = json.load(open(os.path.join(dossier, "intrinsic.json")))["intrinsic_matrix"]
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    t0 = time.time()
    MAILLE = 0.04                                   # la carte du ruban : un point par cube de 4 cm et par couleur
    carte = [dict(), dict()]                        # 0 = rouge, 1 = vert : clé = cube, valeur = [somme xyz, nombre]

    def ruban_de(i):
        """Points du ruban vus dans l'image i : (xyz caméra, couleur 0/1)."""
        bgr = cv2.imread(couleurs[i]); p = cv2.imread(profs[i], cv2.IMREAD_UNCHANGED)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
        vif = (s > 120) & (v > 150) & (p > 500) & (p < 5000)
        rouge = vif & ((h < 8) | (h > 168))
        vert = vif & (h > 45) & (h < 85)
        pts, lab = [], []
        for c, m in ((0, rouge), (1, vert)):
            vv, uu = np.nonzero(m)
            if len(vv) > 400:
                k = np.random.default_rng(i).choice(len(vv), 400, replace=False); vv, uu = vv[k], uu[k]
            z = p[vv, uu] / 1000.0
            pts.append(np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], 1)); lab.append(np.full(len(vv), c))
        return np.concatenate(pts), np.concatenate(lab)

    def points_carte(c):
        if not carte[c]:
            return np.zeros((0, 3))
        return np.array([v[0] / v[1] for v in carte[c].values() if v[1] >= 3])

    def ajoute(monde, lab):
        for c in (0, 1):
            for q in monde[lab == c]:
                cle = tuple(np.floor(q / MAILLE).astype(int))
                e = carte[c].setdefault(cle, [np.zeros(3), 0]); e[0] += q; e[1] += 1

    finales, corr = [None] * n, np.zeros(3)
    journal, vues, corrigees = [], 0, 0
    for i in range(n):
        if etats[i] == 0:
            continue
        if etats[i] == 2:
            corr = np.zeros(3)                       # rupture : le suivi vient d'être recalé sur ses repères, on repart de zéro
        cam, lab = ruban_de(i)
        P = poses[i].copy(); P[:3, 3] += corr
        if len(cam) >= 60:
            vues += 1
            monde = cam @ P[:3, :3].T + P[:3, 3]
            cartes = [points_carte(0), points_carte(1)]
            dep, nb = np.zeros(3), 0
            for _ in range(6):
                ecarts = []
                for c in (0, 1):
                    A, B = monde[lab == c] + dep, cartes[c]
                    if len(A) < 10 or len(B) < 10:
                        continue
                    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(2)
                    j = d2.argmin(1); proche = d2[np.arange(len(A)), j] < 0.8 ** 2
                    ecarts.append((B[j] - A)[proche])
                if not ecarts:
                    break
                e = np.concatenate(ecarts); nb = len(e)
                if nb < 40:
                    break
                dep += np.median(e, 0)
            if nb >= 40 and 0.03 < np.linalg.norm(dep) < 1.2:
                corr = corr + dep; P[:3, 3] += dep; monde = monde + dep; corrigees += 1
                journal.append([i, round(float(np.linalg.norm(dep)), 3), [round(float(x), 3) for x in corr]])
            ajoute(monde, lab)
        finales[i] = P
        if i % 500 == 0:
            print("ruban : image", i, "/", n, "| vues", vues, "| corrigees", corrigees, "| carte", len(carte[0]), "+", len(carte[1]), "cubes |", round(time.time() - t0), "s", flush=True)

    # --- fusion unique ---
    appareil = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    intr = o3c.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64))
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32), ((1), (1), (3)), voxel, 16, 80000, appareil)
    fondues = 0
    for i in range(n):
        if finales[i] is None:
            continue
        prof = o3d.t.io.read_image(profs[i]).to(appareil); coul = o3d.t.io.read_image(couleurs[i]).to(appareil)
        ext = o3c.Tensor(np.linalg.inv(finales[i]))
        vbg.integrate(vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, dmax), prof, coul, intr, intr, ext, 1000.0, dmax)
        fondues += 1
    nuage = vbg.extract_point_cloud(3.0, 8000000).to_legacy()
    o3d.io.write_point_cloud(os.path.join(dossier, nom + ".ply"), nuage)
    leger = nuage.voxel_down_sample(max(voxel * 1.5, 0.015))
    if len(leger.points) > 900000:
        leger = leger.random_down_sample(900000 / len(leger.points))
    xyz, rvb = np.asarray(leger.points) * np.array([1, -1, 1]), np.asarray(leger.colors)
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(dossier, nom + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    json.dump([None if p is None else p.tolist() for p in finales], open(os.path.join(dossier, "trajectoire-" + nom + ".json"), "w"))
    bilan = dict(images_total=n, images_avec_ruban=vues, images_corrigees=corrigees, plus_grande_correction_m=max([j[1] for j in journal], default=0),
                 carte_cubes_rouges=len(carte[0]), carte_cubes_verts=len(carte[1]), images_fondues=fondues, points_complets=len(nuage.points), points_page=len(q),
                 duree_s=round(time.time() - t0, 1), corrections=journal)
    json.dump(bilan, open(os.path.join(dossier, "ruban-" + nom + ".json"), "w"), ensure_ascii=False)
    bilan["corrections"] = bilan["corrections"][:12]
    print(bilan)


if __name__ == "__main__":
    main()
