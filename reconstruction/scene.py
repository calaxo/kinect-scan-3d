"""Mesures de la pièce à partir d'un modèle redressé (demande de l'auteur : angles des murs, drapé de la toile,
table à manger, objets sous la Kinect).

1. Plans : RANSAC successifs (2 cm), on garde les grands ; pour chacun : orientation (horizontal / vertical / penché),
   position, taille, planéité (écart-type des points autour du plan, après retrait des points à plus de 3 cm).
2. Angles entre toutes les paires de grands plans (coins mur-mur, mur-plafond, table-sol…) et écart à 90° ou 0°.
3. Drapé de la toile : sur la zone de la toile (le grand mur, x > --x-toile), carte de l'écart au plan du mur, amplitude
   (p5..p95), creux et bosses, et espacement dominant des plis (transformée de Fourier selon x).
4. Hauteurs : de chaque plan horizontal au plafond et au sol (si vus), ex. hauteur de la table.

    python scene.py /scans/<balayage> [--nom accel-icp-niv] [--x-toile auto]
Écrit scene.json, scene-plans.png (plans en couleurs) et toile.png.
"""
import json, os, sys
import numpy as np
import open3d as o3d


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp-niv")
    m = o3d.io.read_point_cloud(os.path.join(d, nom + ".ply")).voxel_down_sample(0.01)
    P = np.asarray(m.points); C = np.asarray(m.colors)
    reste = np.arange(len(P)); plans = []
    for _ in range(14):
        if len(reste) < 3000: break
        q = m.select_by_index(reste)
        (a, b, c, e), idx = q.segment_plane(0.02, 3, 2000)
        if len(idx) < 2500: break
        n = np.array([a, b, c]); s = np.linalg.norm(n); n, e = n / s, e / s
        pts = np.asarray(q.points)[idx]
        # ne garder que le plus grand morceau connexe (RANSAC colle parfois deux surfaces coplanaires éloignées)
        lab = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).cluster_dbscan(0.05, 30))
        if lab.max() < 0: reste = np.delete(reste, idx); continue
        grand = np.bincount(lab[lab >= 0]).argmax(); garde = lab == grand
        pts = pts[garde]; idx_g = np.asarray(idx)[garde]
        cen = pts.mean(0); _, _, vt = np.linalg.svd(pts - cen, full_matrices=False); n = vt[2]
        if n[np.argmax(np.abs(n))] < 0: n = -n
        dist = (pts - cen) @ n
        typ = "horizontal" if abs(n[1]) > 0.95 else ("vertical" if abs(n[1]) < 0.1 else "penché")
        u = vt[0]; w = vt[1]
        plans.append({"normale": np.round(n, 4).tolist(), "centre_m": np.round(cen, 3).tolist(), "type": typ, "points": int(len(pts)),
                      "etendue_m": [round(float(np.ptp(pts @ u)), 2), round(float(np.ptp(pts @ w)), 2)],
                      "planeite_mm": round(float(np.std(dist)) * 1000, 1), "_pts": pts})
        reste = np.delete(reste, idx)
    plans.sort(key=lambda p: -p["points"])
    # angles entre paires
    paires = []
    for i in range(len(plans)):
        for j in range(i + 1, len(plans)):
            ni, nj = np.array(plans[i]["normale"]), np.array(plans[j]["normale"])
            ang = float(np.degrees(np.arccos(np.clip(abs(ni @ nj), 0, 1))))
            proche = 90 if ang > 45 else 0
            # se touchent-ils ? (points à moins de 8 cm l'un de l'autre)
            from scipy.spatial import cKDTree
            dmin = cKDTree(plans[j]["_pts"][::5]).query(plans[i]["_pts"][::5], k=1)[0].min()
            if dmin < 0.08:
                paires.append({"plans": [i, j], "types": [plans[i]["type"], plans[j]["type"]], "angle_deg": round(ang, 2), "ecart_a_%d_deg" % proche: round(ang - proche, 2)})
    hor = [i for i, p in enumerate(plans) if p["type"] == "horizontal"]
    hauteurs = []
    if hor:
        ys = {i: plans[i]["centre_m"][1] for i in hor}          # y vers le bas
        haut, bas = min(ys, key=ys.get), max(ys, key=ys.get)
        for i in hor:
            hauteurs.append({"plan": i, "sous_le_plus_haut_m": round(ys[i] - ys[haut], 3), "au_dessus_du_plus_bas_m": round(ys[bas] - ys[i], 3)})
    res = {"plans": [{k: v for k, v in p.items() if k != "_pts"} for p in plans], "coins": paires, "hauteurs": hauteurs}

    # drapé de la toile : sur le plus grand plan vertical face à la Kinect (normale ≈ z)
    ver = [i for i, p in enumerate(plans) if p["type"] == "vertical" and abs(p["normale"][2]) > 0.9]
    if ver:
        i = ver[0]; n = np.array(plans[i]["normale"]); cen = np.array(plans[i]["centre_m"])
        dist = (P - cen) @ n
        zone = np.abs(dist) < 0.10
        X, Y, D, CC = P[zone, 0], P[zone, 1], dist[zone], C[zone]
        r = 0.01; ix = ((X - X.min()) / r).astype(int); iy = ((Y - Y.min()) / r).astype(int)
        W, H = ix.max() + 1, iy.max() + 1
        s = np.zeros((H, W)); k = np.zeros((H, W)); lum = np.zeros((H, W))
        np.add.at(s, (iy, ix), D); np.add.at(k, (iy, ix), 1); np.add.at(lum, (iy, ix), CC.mean(1))
        M = np.where(k > 0, s / np.maximum(k, 1), np.nan); L = np.where(k > 0, lum / np.maximum(k, 1), np.nan)
        # la toile = zone sombre à motifs ; mur nu = clair et uniforme. Séparation par la luminance locale (médiane par colonne)
        x_toile = arg("--x-toile", "auto")
        colL = np.nanmedian(L, 0)
        if x_toile == "auto":
            sombre = colL < np.nanpercentile(colL, 50)
            cols = np.flatnonzero(sombre)
        else:
            cols = np.flatnonzero(X.min() + np.arange(W) * r < float(x_toile))
        T = M[:, cols]
        res["toile"] = {"colonnes_cm": [int(cols.min()), int(cols.max())] if len(cols) else None,
                        "x_m": [round(float(X.min() + cols.min() * r), 2), round(float(X.min() + cols.max() * r), 2)] if len(cols) else None,
                        "relief_p5_p95_mm": [round(float(np.nanpercentile(T, 5)) * 1000, 1), round(float(np.nanpercentile(T, 95)) * 1000, 1)],
                        "ecart_type_mm": round(float(np.nanstd(T)) * 1000, 1)}
        mur = np.delete(np.arange(W), cols); Mm = M[:, mur]
        res["mur_nu_meme_plan"] = {"ecart_type_mm": round(float(np.nanstd(Mm)) * 1000, 1) if Mm.size else None}
        # espacement des plis : spectre des lignes de la toile (selon x)
        spec = []
        for row in T:
            v = row[~np.isnan(row)]
            if len(v) > 40:
                v = v - v.mean(); f = np.abs(np.fft.rfft(v * np.hanning(len(v)))); fr = np.fft.rfftfreq(len(v), r)
                spec.append(np.interp(np.linspace(0.5, 20, 200), fr, f))
        if spec:
            sp = np.mean(spec, 0); fr = np.linspace(0.5, 20, 200); pic = fr[np.argmax(sp[3:]) + 3]
            res["toile"]["espacement_dominant_des_plis_cm"] = round(100 / pic, 1)
        from PIL import Image
        v = np.clip((np.nan_to_num(M) + 0.03) / 0.06, 0, 1)
        rgb = np.stack([v, 1 - np.abs(v - 0.5) * 2, 1 - v], 2); rgb[np.isnan(M)] = 0
        Image.fromarray((rgb * 255).astype(np.uint8)).resize((W * 3, H * 3), Image.NEAREST).save(os.path.join(d, "toile.png"))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(os.path.join(d, "scene.json"), "w"), ensure_ascii=False, indent=1)
    # vue de dessus/face des plans en couleurs
    pal = np.random.default_rng(1).uniform(0.2, 1, (len(plans), 3))
    pc = o3d.geometry.PointCloud()
    for i, p in enumerate(plans):
        q = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p["_pts"])); q.paint_uniform_color(pal[i]); pc += q
    o3d.io.write_point_cloud(os.path.join(d, "scene-plans.ply"), pc)


if __name__ == "__main__":
    main()
