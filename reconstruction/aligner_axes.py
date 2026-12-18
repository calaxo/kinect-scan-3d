"""Redresse un modèle sur les axes de la pièce (remarque de l'auteur : en mode cubes, tout est « décalé d'un angle »).
Le repère d'un calcul est celui de la première image ; si la Kinect était penchée (balayage : −27°), le plafond et les murs
sont de biais par rapport à la grille, et les cubes font des escaliers. On tourne tout d'un bloc pour que le plafond soit
horizontal et le grand mur face à l'axe z : points, surfaces en triangles et trajet.

    python aligner_axes.py /scans/<dossier> --nom <modele>      (écrit la version <modele>-niv)

Plans : RANSAC successifs sur le modèle allégé ; « horizontal » = le grand plan dont la normale est la plus proche de l'axe
vertical de la caméra au départ (y) ; « mur » = le plus grand plan presque perpendiculaire à lui.
"""
import json, os, struct, sys
import numpy as np
import open3d as o3d


def arg(nom, defaut):
    return sys.argv[sys.argv.index(nom) + 1] if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "scan"); sortie = nom + "-niv"
    suf = "" if nom == "scan" else "-" + nom
    nu = o3d.io.read_point_cloud(os.path.join(d, nom + ".ply"))
    q = nu.voxel_down_sample(0.03); plans = []
    for _ in range(8):
        if len(q.points) < 2000:
            break
        (a, b, c, e), idx = q.segment_plane(0.03, 3, 1000)
        n = np.array([a, b, c]); n /= np.linalg.norm(n); plans.append((n, len(idx)))
        q = q.select_by_index(idx, invert=True)
    hor = max([p for p in plans if abs(p[0][1]) > 0.5], key=lambda p: p[1])[0]     # repère du calcul : y vers le bas
    hor = hor if hor[1] < 0 else -hor                                                # normale vers le haut (−y)
    murs = [p for p in plans if abs(p[0] @ hor) < 0.3]
    mur = max(murs, key=lambda p: p[1])[0] if murs else np.array([0, 0, 1.0])
    mur = mur - hor * (mur @ hor); mur /= np.linalg.norm(mur)
    if mur[2] < 0:
        mur = -mur
    # nouvelle base : y' = −haut (y vers le bas), z' = normale du mur, x' = y' × z'
    y_ = -hor; z_ = mur; x_ = np.cross(y_, z_)
    R = np.stack([x_, y_, z_])                     # lignes : coordonnées dans la nouvelle base
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print("rotation appliquée : %.1f° (plafond/sol penché de %.1f° au départ)" % (angle, np.degrees(np.arccos(abs(hor[1])))), flush=True)
    M = np.identity(4); M[:3, :3] = R
    nu.transform(M); o3d.io.write_point_cloud(os.path.join(d, sortie + ".ply"), nu)
    S = np.diag([1.0, -1.0, 1.0])                  # page : y vers le haut
    Rp = S @ R @ S
    # .bin de la page
    b = open(os.path.join(d, nom + ".bin"), "rb").read(); k = struct.unpack("<I", b[:4])[0]
    xyz = np.frombuffer(b, "<i2", k * 3, 8).reshape(k, 3).astype(np.float64) / 1000.0
    xyz = xyz @ Rp.T
    with open(os.path.join(d, sortie + ".bin"), "wb") as f:
        f.write(b[:8] + np.clip(xyz * 1000, -32000, 32000).astype("<i2").tobytes() + b[8 + k * 6:])
    # surfaces en triangles
    for fm in ("-maillage.bin", "-maillage-lisse.bin"):
        src = os.path.join(d, nom + fm)
        if not os.path.exists(src):
            continue
        b = open(src, "rb").read(); nv, nt, _ = struct.unpack("<III", b[:12])
        v = np.frombuffer(b, "<i2", nv * 3, 12).reshape(nv, 3).astype(np.float64) / 1000.0 @ Rp.T
        nr = np.frombuffer(b, np.int8, nv * 3, 12 + nv * 9).reshape(nv, 3).astype(np.float64) / 127.0 @ Rp.T
        with open(os.path.join(d, sortie + fm), "wb") as f:
            f.write(b[:12] + np.clip(v * 1000, -32000, 32000).astype("<i2").tobytes() + b[12 + nv * 6:12 + nv * 9]
                    + np.clip(nr * 127, -127, 127).astype(np.int8).tobytes() + b[12 + nv * 12:])
    # trajet et fichiers d'accompagnement
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire" + suf + ".json")))]
    json.dump([(M @ p).tolist() for p in poses], open(os.path.join(d, "trajectoire-" + sortie + ".json"), "w"))
    for k_ in ("etats", "images", "progression"):
        f = os.path.join(d, k_ + suf + ".json")
        if os.path.exists(f):
            open(os.path.join(d, k_ + "-" + sortie + ".json"), "w", encoding="utf-8").write(open(f, encoding="utf-8").read())
    print("écrit la version", sortie, flush=True)


if __name__ == "__main__":
    main()
