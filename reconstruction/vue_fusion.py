"""Vue de dessus de deux scans superposés, pour juger un accrochage à l'œil : premier scan en gris, second en rouge.

    python vue_fusion.py /scans/<dossier1> <nom1> /scans/<dossier2> <nom2> <sortie.png> <T1.npy> [<T2.npy> ...]

Une vignette par déplacement proposé. Le plafond et le sol sont retirés (on ne garde que ce qui est entre 0,3 m au-dessus du sol
et 0,3 m sous le plafond), pour voir les murs et les meubles.
"""
import sys
import numpy as np
import open3d as o3d
import cv2


def main():
    d1, n1, d2, n2, sortie = sys.argv[1:6]
    Ts = [np.load(f) for f in sys.argv[6:]]
    A = o3d.io.read_point_cloud(d1 + "/" + n1 + ".ply").voxel_down_sample(0.02)
    B = o3d.io.read_point_cloud(d2 + "/" + n2 + ".ply").voxel_down_sample(0.02)
    pa, pb = np.asarray(A.points), np.asarray(B.points)
    # verticale : axe de plus faible étendue ? non : la normale du plus grand plan horizontal supposé (plafond) ; à défaut −y du calcul
    (a, b, c, d), _ = A.segment_plane(0.03, 3, 500)
    up = np.array([a, b, c]); up /= np.linalg.norm(up)
    if abs(up[1]) < 0.7:
        up = np.array([0.0, -1.0, 0.0])
    if up[1] > 0:
        up = -up
    x = np.cross(up, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(up, x)
    M = np.stack([x, y, up])
    qa = pa @ M.T
    z_bas, z_haut = np.percentile(qa[:, 2], 2), np.percentile(qa[:, 2], 98)
    lo, hi = qa[:, :2].min(0) - 0.5, qa[:, :2].max(0) + 0.5
    px = 120  # pixels par mètre
    W, H = int((hi[0] - lo[0]) * px), int((hi[1] - lo[1]) * px)
    vignettes = []
    for k, T in enumerate(Ts):
        im = np.full((H, W, 3), 255, np.uint8)
        qb = (pb @ T[:3, :3].T + T[:3, 3]) @ M.T
        for q, coul in ((qa, (150, 150, 150)), (qb, (40, 40, 220))):
            m = (q[:, 2] > z_bas + 0.3) & (q[:, 2] < z_haut - 0.3)
            ij = ((q[m, :2] - lo) * px).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
            im[ij[ok, 1], ij[ok, 0]] = coul
        cv2.putText(im, "essai %d" % (k + 1), (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        vignettes.append(im)
    cv2.imwrite(sortie, np.concatenate(vignettes, 1))
    print("écrit", sortie, W * len(Ts), "x", H)


if __name__ == "__main__":
    main()
