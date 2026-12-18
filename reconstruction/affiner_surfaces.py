"""Affine une trajectoire déjà à peu près juste (ex. recalée sur le ruban) en collant les surfaces entre elles.

    python affiner_surfaces.py /scans/<dossier> [--base rubans-edite] [--nom surfaces] [--tranche 150]

1. Le scan est coupé en tranches de --tranche positions (≈ 10 s). Chaque tranche donne un nuage (profondeur, une image sur 5,
   points tous les 8 pixels), dans le monde avec la pose actuelle, allégé à 3 cm, avec normales.
2. Chaque paire de tranches qui se recouvrent est recalée par collage de surfaces (ICP point-plan, 8 cm puis 4 cm). Acceptée
   si au moins 30 % des points collent et si le déplacement reste petit (la trajectoire de départ est déjà presque juste).
3. Graphe de poses d'Open3D : un nœud par tranche, une arête entre tranches successives (le suivi, sûr) et une par paire
   acceptée (douteuse : l'optimisation peut la rejeter). Optimisation globale ; la première tranche sert de référence.
4. La correction de chaque tranche est appliquée à ses positions, interpolée en douceur d'un centre de tranche au suivant.
Écrit trajectoire-<nom>.json, etats, images, progression, edition-<nom>.json ([]), surfaces-<nom>.json (bilan).
"""
import json, os, sys, time
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as Rot, Slerp

RG = o3d.pipelines.registration


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/")
    base, nom, T = arg("--base", "rubans-edite"), arg("--nom", "surfaces"), arg("--tranche", 150, int)
    sb = "" if base == "scan" else "-" + base
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + sb + ".json")))]
    etats = json.load(open(os.path.join(d, "etats" + sb + ".json")))
    origine = json.load(open(os.path.join(d, "images" + sb + ".json")))
    prog = json.load(open(os.path.join(d, "progression" + sb + ".json"), encoding="utf-8"))
    n = min(len(poses), len(etats), len(origine))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]
    fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    racine = os.path.dirname(d)
    vv, uu = np.mgrid[4:480:8, 4:640:8]
    t0 = time.time()

    tranches, nuages = [], []
    for a in range(0, n, T):
        b = min(n, a + T); tous = []
        for i in range(a, b, 5):
            if etats[i] == 0:
                continue
            p = o3d.io.read_image(os.path.join(racine, origine[i][0], "depth", "%06d.png" % origine[i][1]))
            z = np.asarray(p)[vv, uu].astype(np.float64) / 1000.0
            ok = (z > 0.5) & (z < 3.5)
            c = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
            tous.append(c @ poses[i][:3, :3].T + poses[i][:3, 3])
        if not tous:
            continue
        nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(tous))).voxel_down_sample(0.03)
        if len(nu.points) < 2000:
            continue
        nu.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.09, 30))
        tranches.append((a, b)); nuages.append(nu)
    N = len(nuages)
    print("tranches :", N, "|", round(time.time() - t0), "s", flush=True)

    graphe = RG.PoseGraph()
    for _ in range(N):
        graphe.nodes.append(RG.PoseGraphNode(np.identity(4)))
    boites = [(np.asarray(nu.points).min(0), np.asarray(nu.points).max(0)) for nu in nuages]
    paires = acceptees = 0
    for i in range(N):
        for j in range(i + 1, N):
            (a0, a1), (b0, b1) = boites[i], boites[j]
            if (np.minimum(a1, b1) - np.maximum(a0, b0) < 0.3).any():
                continue                                   # boîtes qui ne se recouvrent pas
            paires += 1
            r = RG.registration_icp(nuages[j], nuages[i], 0.08, np.identity(4), RG.TransformationEstimationPointToPlane())
            r = RG.registration_icp(nuages[j], nuages[i], 0.04, r.transformation, RG.TransformationEstimationPointToPlane())
            Tij = np.array(r.transformation)
            dep = np.linalg.norm(Tij[:3, 3]); ang = np.degrees(np.arccos(np.clip((np.trace(Tij[:3, :3]) - 1) / 2, -1, 1)))
            suivantes = j == i + 1
            if not suivantes and (r.fitness < 0.3 or dep > 0.4 or ang > 8):
                continue
            info = RG.get_information_matrix_from_point_clouds(nuages[j], nuages[i], 0.04, Tij)
            # nœud k : pose de correction de la tranche k ; arête (j -> i) : Tij amène la tranche j sur la tranche i
            graphe.edges.append(RG.PoseGraphEdge(j, i, Tij, info, uncertain=not suivantes))
            acceptees += 1
        if i % 10 == 0:
            print("collages : tranche", i, "/", N, "| paires", paires, "acceptées", acceptees, "|", round(time.time() - t0), "s", flush=True)
    opt = RG.GlobalOptimizationOption(max_correspondence_distance=0.04, edge_prune_threshold=0.25, preference_loop_closure=1.0, reference_node=0)
    RG.global_optimization(graphe, RG.GlobalOptimizationLevenbergMarquardt(), RG.GlobalOptimizationConvergenceCriteria(), opt)
    G = [np.array(nd.pose) for nd in graphe.nodes]
    gardees = len(graphe.edges)
    stats = [(round(float(np.degrees(Rot.from_matrix(g[:3, :3]).magnitude())), 2), round(float(np.linalg.norm(g[:3, 3])) * 100, 1)) for g in G]
    print("arêtes gardées après optimisation :", gardees, "| correction max", max(s[0] for s in stats), "°", max(s[1] for s in stats), "cm", flush=True)

    # Les nœuds d'Open3D : pose du nœud = passage du repère de la tranche au monde. Les nuages étant déjà dans le monde,
    # la correction d'une tranche est donc sa pose de nœud ; interpolée entre centres de tranches.
    cs = np.array([(a + b) / 2 for a, b in tranches])
    sl = Slerp(cs, Rot.from_matrix([g[:3, :3] for g in G])); trs = np.array([g[:3, 3] for g in G])
    nouvelles = []
    for i in range(n):
        x = min(max(i, cs[0]), cs[-1])
        g = np.identity(4); g[:3, :3] = sl([x]).as_matrix()[0]; g[:3, 3] = [np.interp(x, cs, trs[:, k]) for k in range(3)]
        nouvelles.append(g @ poses[i])

    sn = "-" + nom
    json.dump([p.tolist() for p in nouvelles], open(os.path.join(d, "trajectoire" + sn + ".json"), "w"))
    json.dump(etats[:n], open(os.path.join(d, "etats" + sn + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images" + sn + ".json"), "w"))
    p2 = dict(prog); p2["corrige_par"] = "affiner_surfaces.py (graphe de poses par tranches), base " + base
    open(os.path.join(d, "progression" + sn + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    f_ed = os.path.join(d, "edition" + sn + ".json")
    if not os.path.exists(f_ed):
        open(f_ed, "w", encoding="utf-8").write("[]")
    bilan = {"base": base, "tranches": N, "paires_essayees": paires, "aretes": acceptees, "aretes_gardees": gardees,
             "correction_max_deg": max(s[0] for s in stats), "correction_max_cm": max(s[1] for s in stats),
             "correction_mediane_deg": float(np.median([s[0] for s in stats])), "correction_mediane_cm": float(np.median([s[1] for s in stats])),
             "duree_s": round(time.time() - t0, 1)}
    json.dump(bilan, open(os.path.join(d, "surfaces" + sn + ".json"), "w"), ensure_ascii=False)
    print(bilan, flush=True)


if __name__ == "__main__":
    main()
