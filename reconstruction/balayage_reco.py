"""Reconstruction d'un balayage : la Kinect est fixe sur son pied, seul son moteur la fait pencher.

    python balayage_reco.py /scans/<dossier_balayage> [--voxel 0.006] [--affiner]

Le seul mouvement possible est une rotation autour de l'axe du moteur : un axe horizontal (l'axe x de la caméra) qui passe
par un point P, à quelques centimètres sous l'objectif. L'accéléromètre donne l'angle de chaque image.
1. Angle de chaque image : tangage tiré de l'accéléromètre (accel.csv), déroulé, compté depuis la première image.
2. Position de l'axe (P = (0, py, pz) dans le repère de la caméra), sens de l'angle et retard de l'accéléromètre : cherchés
   par optimisation (grille grossière puis Nelder-Mead) en maximisant la cohérence : part des points d'une image qui tombent
   à moins de 1,5 cm des points des autres images, sur 40 images réparties.
3. Fusion de toutes les images avec ces positions (modèle « accel »).
4. --affiner : chaque angle est ensuite recalé contre le modèle (une seule inconnue par image : l'angle autour de l'axe
   trouvé), puis fusion à nouveau (modèle « accel-icp »).
Écrit <nom>.ply / .bin, trajectoire-, etats-, images-, progression-<nom>.json, balayage-reco.json (bilan).
"""
import glob, json, os, struct, sys, time
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/")
    voxel = arg("--voxel", 0.006)
    couleurs = sorted(glob.glob(os.path.join(d, "color", "*.jpg"))); profs = sorted(glob.glob(os.path.join(d, "depth", "*.png")))
    n = min(len(couleurs), len(profs))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    a = np.loadtxt(os.path.join(d, "accel.csv"), delimiter=",")
    num, t_acc = a[:, 0].astype(int), a[:, 1] - a[:, 5] / 1000.0           # heure de la mesure (image − âge de la mesure)
    g = np.stack([-a[:, 2], -a[:, 3], a[:, 4]], 1); g /= np.linalg.norm(g, axis=1, keepdims=True)
    tang = np.unwrap(np.arctan2(g[:, 2], g[:, 1]))                          # radians, déroulé
    t_img = a[:, 1]
    t0 = time.time()

    def angles(retard):
        """angle de chaque image (radians depuis la première), avec un retard (s) de l'accéléromètre corrigé, lissé"""
        th = np.interp(t_img + retard, t_acc, tang)
        th = np.convolve(np.pad(th, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        return th - th[0]

    vv, uu = np.mgrid[4:480:8, 4:640:8]

    def pts(i):
        z = np.asarray(o3d.io.read_image(profs[i]))[vv, uu].astype(np.float64) / 1000.0
        ok = (z > 0.5) & (z < 4.0)
        return np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)

    choix = np.linspace(0, n - 1, 40).astype(int)
    P_img = {i: pts(i) for i in choix}

    def pose(theta, py, pz):
        R = Rot.from_rotvec([theta, 0, 0]).as_matrix(); P = np.array([0, py, pz])
        M = np.identity(4); M[:3, :3] = R; M[:3, 3] = P - R @ P
        return M

    def coherence(x):
        py, pz, sens, retard = x
        th = angles(retard) * sens
        W = [P_img[i] @ pose(th[i], py, pz)[:3, :3].T + pose(th[i], py, pz)[:3, 3] for i in choix]
        bon = tot = 0
        for k in range(0, len(choix), 3):           # chaque 3e image contre toutes les autres
            autres = np.concatenate([W[j] for j in range(len(choix)) if abs(j - k) > 2])
            dd, _ = cKDTree(autres).query(W[k], k=1)
            bon += (dd < 0.015).sum(); tot += len(dd)
        return bon / tot

    # grille grossière : sens de l'angle, position de l'axe, retard
    meilleur = (-1, None)
    for sens in (1, -1):
        for py in (-0.10, -0.05, 0.0, 0.05, 0.10):
            for pz in (-0.10, -0.05, 0.0, 0.05):
                c = coherence([py, pz, sens, 0.0])
                if c > meilleur[0]:
                    meilleur = (c, [py, pz, sens, 0.0])
    print("grille : cohérence %.3f pour axe y=%.2f z=%.2f, sens %+d (%.0f s)" % (meilleur[0], meilleur[1][0], meilleur[1][1], meilleur[1][2], time.time() - t0), flush=True)
    sens = meilleur[1][2]
    res = minimize(lambda x: -coherence([x[0], x[1], sens, x[2]]), [meilleur[1][0], meilleur[1][1], 0.0], method="Nelder-Mead",
                   options={"maxfev": 80, "xatol": 0.002, "fatol": 1e-4, "initial_simplex": [[meilleur[1][0], meilleur[1][1], 0], [meilleur[1][0] + 0.03, meilleur[1][1], 0], [meilleur[1][0], meilleur[1][1] + 0.03, 0], [meilleur[1][0], meilleur[1][1], 0.05]]})
    py, pz, retard = res.x
    c0 = coherence([0, 0, sens, 0.0])
    print("optimisé : cohérence %.3f (axe au centre optique, sans retard : %.3f) ; axe y=%.3f m z=%.3f m, retard %.0f ms (%.0f s)" % (-res.fun, c0, py, pz, retard * 1000, time.time() - t0), flush=True)
    th = angles(retard) * sens
    print("amplitude du balayage : %.1f°" % np.degrees(th.max() - th.min()), flush=True)

    app = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    intr = o3c.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64))

    def fondre(poses, nom):
        vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.uint16, o3c.uint16), ((1), (1), (3)), voxel, 16, 50000, app)
        for i in range(n):
            prof = o3d.t.io.read_image(profs[i]).to(app); coul = o3d.t.io.read_image(couleurs[i]).to(app)
            ext = o3c.Tensor(np.linalg.inv(poses[i]))
            vbg.integrate(vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, 4.0), prof, coul, intr, intr, ext, 1000.0, 4.0)
        nu = vbg.extract_point_cloud(3.0, 8000000).to_legacy()
        o3d.io.write_point_cloud(os.path.join(d, nom + ".ply"), nu)
        leger = nu.voxel_down_sample(voxel * 1.3)
        xyz, rvb = np.asarray(leger.points) * np.array([1, -1, 1]), np.asarray(leger.colors)
        if rvb.size and rvb.max() > 1.5:
            rvb = rvb / 255.0
        q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
        with open(os.path.join(d, nom + ".bin"), "wb") as f:
            f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
        json.dump([p.tolist() for p in poses], open(os.path.join(d, "trajectoire-" + nom + ".json"), "w"))
        json.dump([1] * n, open(os.path.join(d, "etats-" + nom + ".json"), "w"))
        json.dump([[os.path.basename(d), int(os.path.basename(c)[:6])] for c in couleurs[:n]], open(os.path.join(d, "images-" + nom + ".json"), "w"))
        json.dump({"etat": "terminé", "voxel_m": voxel, "corrections": 0}, open(os.path.join(d, "progression-" + nom + ".json"), "w"))
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import maillage
            for lisse in (False, True):
                maillage.ecrire(vbg.extract_triangle_mesh(3.0).to_legacy(), os.path.join(d, nom), 400000, lisse)
        except Exception as e:
            print("surfaces impossibles :", repr(e)[:200], flush=True)
        print(nom, ":", len(nu.points), "points", flush=True)
        return len(nu.points)

    poses = [pose(th[i], py, pz) for i in range(n)]
    pts_accel = fondre(poses, "accel")
    bilan = {"coherence_axe_au_centre": round(c0, 4), "coherence_optimisee": round(-res.fun, 4), "axe_y_m": round(float(py), 4), "axe_z_m": round(float(pz), 4),
             "sens": sens, "retard_ms": round(float(retard) * 1000), "amplitude_deg": round(float(np.degrees(th.max() - th.min())), 1), "points_accel": pts_accel}

    if "--affiner" in sys.argv:
        # une seule inconnue par image : l'angle autour de l'axe trouvé ; recalage contre le modèle « accel » rendu à la pose
        modele = o3d.t.pipelines.slam.Model(voxel, 16, 50000, o3c.Tensor(np.identity(4)), app)
        entree = o3d.t.pipelines.slam.Frame(480, 640, intr, app); rendu = o3d.t.pipelines.slam.Frame(480, 640, intr, app)
        for i in range(0, n, 2):                                   # modèle de référence (une image sur deux)
            entree.set_data_from_image("depth", o3d.t.io.read_image(profs[i]).to(app))
            entree.set_data_from_image("color", o3d.t.io.read_image(couleurs[i]).to(app))
            modele.update_frame_pose(i // 2, o3c.Tensor(poses[i])); modele.integrate(entree, 1000.0, 4.0, 8.0)
        k0 = n
        corr = []
        th2 = th.copy()
        for i in range(n):
            entree.set_data_from_image("depth", o3d.t.io.read_image(profs[i]).to(app))
            entree.set_data_from_image("color", o3d.t.io.read_image(couleurs[i]).to(app))
            modele.update_frame_pose(k0 + i, o3c.Tensor(poses[i])); modele.synthesize_model_frame(rendu, 1000.0, 0.3, 4.0, 8.0, False)
            try:
                dT = modele.track_frame_to_model(entree, rendu, 1000.0, 4.0, 0.05).transformation.cpu().numpy()
                dth = float(Rot.from_matrix(dT[:3, :3]).as_rotvec()[0])          # composante autour de l'axe x (repère local = même axe)
                if abs(np.degrees(dth)) < 3:
                    th2[i] = th[i] + dth; corr.append(np.degrees(dth))
            except Exception:
                pass
        # lissage léger : le moteur ne saute pas
        th2 = np.convolve(np.pad(th2, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        poses2 = [pose(th2[i], py, pz) for i in range(n)]
        bilan["affinage_correction_mediane_deg"] = round(float(np.median(np.abs(corr))) if corr else 0, 3)
        bilan["coherence_apres_affinage"] = None
        bilan["points_accel_icp"] = fondre(poses2, "accel-icp")
        print("affinage : correction médiane %.2f°" % bilan["affinage_correction_mediane_deg"], flush=True)
    bilan["duree_s"] = round(time.time() - t0, 1)
    json.dump(bilan, open(os.path.join(d, "balayage-reco.json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
