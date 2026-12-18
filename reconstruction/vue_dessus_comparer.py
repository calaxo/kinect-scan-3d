"""Vues de dessus côte à côte de plusieurs modèles d'un même dossier (murs seulement : sol et plafond retirés).

    python vue_dessus_comparer.py /scans/<dossier> <sortie.png> <modele1> <modele2> ...
"""
import sys
import numpy as np
import open3d as o3d
import cv2


def main():
    d, sortie, noms = sys.argv[1], sys.argv[2], sys.argv[3:]
    vignettes = []
    for nom in noms:
        nu = o3d.io.read_point_cloud(d + "/" + nom + ".ply").voxel_down_sample(0.02)
        p = np.asarray(nu.points)
        (a, b, c, _), _ = nu.segment_plane(0.03, 3, 500)
        up = np.array([a, b, c]); up /= np.linalg.norm(up)
        if abs(up[1]) < 0.7:
            up = np.array([0.0, -1.0, 0.0])
        if up[1] > 0:
            up = -up
        x = np.cross(up, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(up, x)
        q = p @ np.stack([x, y, up]).T
        zb, zh = np.percentile(q[:, 2], 3), np.percentile(q[:, 2], 97)
        m = (q[:, 2] > zb + 0.4) & (q[:, 2] < zh - 0.4)
        q = q[m]
        lo, hi = np.percentile(q[:, :2], 0.5, 0) - 0.3, np.percentile(q[:, :2], 99.5, 0) + 0.3
        px = 100
        W, H = int((hi[0] - lo[0]) * px), int((hi[1] - lo[1]) * px)
        acc = np.zeros((H, W))
        ij = ((q[:, :2] - lo) * px).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
        np.add.at(acc, (ij[ok, 1], ij[ok, 0]), 1)
        im = (255 - np.clip(acc * 25, 0, 255)).astype(np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.putText(im, nom, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 200), 2)
        vignettes.append(im)
    H = max(v.shape[0] for v in vignettes)
    vignettes = [cv2.copyMakeBorder(v, 0, H - v.shape[0], 0, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for v in vignettes]
    cv2.imwrite(sortie, np.concatenate(vignettes, 1))
    print("écrit", sortie)


if __name__ == "__main__":
    main()
