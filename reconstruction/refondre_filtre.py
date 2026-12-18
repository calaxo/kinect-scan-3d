"""Refondre un scan en jetant les mesures de profondeur rasantes ou lointaines (question de l'auteur : « c'est quoi
ces points pas beaux au-dessus et en dessous du plafond, à droite ? »).

Constat : le plafond est net jusqu'à ~2 m de la Kinect (écart 6 mm), puis s'épaissit à 40-70 mm quand on le voit de
loin et en rasant (angle de vue < 30°). La Kinect mesure mal une surface vue de biais : la tache du motif infrarouge
s'étire, et l'erreur croît en plus comme le carré de la distance.

Filtre, image par image, avant la fusion : normale de la surface estimée sur l'image de profondeur (voisins à ±3 px),
angle entre cette normale et le rayon de vue ; on jette les pixels où cet angle dépasse --incidence (degrés) ou dont la
profondeur dépasse --zmax (m). Même trajectoire, mêmes réglages de fusion que l'original.

    python refondre_filtre.py /scans/<dossier> --nom accel-icp-niv [--incidence 70] [--zmax 3.5] [--saut 0.03] [--voxel 0.006] [--sortie nom]
Écrit <nom>-f.ply/.bin, trajectoire/états/images/progression-<nom>-f.json (pour l'éditeur) et filtre.json.
"""
import glob, json, os, struct, sys
import numpy as np
import open3d as o3d
import open3d.core as o3c


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    d = sys.argv[1].rstrip("/"); nom = arg("--nom", "accel-icp-niv", str)
    inc_max = arg("--incidence", 70.0); zmax = arg("--zmax", 3.5); voxel = arg("--voxel", 0.006); saut = arg("--saut", 0.03)
    sortie = arg("--sortie", nom + "-f", str)
    poses = [np.array(p) for p in json.load(open(os.path.join(d, "trajectoire-" + nom + ".json")))]
    profs = sorted(glob.glob(os.path.join(d, "depth", "*.png"))); couls = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
    imgs = json.load(open(os.path.join(d, "images-" + nom + ".json")))
    K = json.load(open(os.path.join(d, "intrinsic.json")))["intrinsic_matrix"]; fx, fy, cx, cy = K[0], K[4], K[6], K[7]
    app = o3c.Device("CUDA:0" if o3c.cuda.is_available() else "CPU:0")
    intr = o3c.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64))
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.uint16, o3c.uint16), ((1), (1), (3)), voxel, 16, 50000, app)
    vv, uu = np.mgrid[0:480, 0:640]; rx, ry = (uu - cx) / fx, (vv - cy) / fy
    gardes = []; s = 3
    for k, (_, num) in enumerate(imgs):
        z = np.asarray(o3d.io.read_image(profs[num])).astype(np.float32) / 1000.0
        X = np.stack([rx * z, ry * z, z], -1)
        dx = np.zeros_like(X); dy = np.zeros_like(X)
        dx[:, s:-s] = X[:, 2 * s:] - X[:, :-2 * s]; dy[s:-s] = X[2 * s:] - X[:-2 * s]
        nrm = np.cross(dx, dy); ln = np.linalg.norm(nrm, axis=-1); ok_n = ln > 1e-9
        ray = np.stack([rx, ry, np.ones_like(rx)], -1); ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        cosi = np.abs((nrm * ray).sum(-1)) / np.maximum(ln, 1e-12)
        valide = (z > 0) & (z < zmax) & ok_n & (cosi > np.cos(np.radians(inc_max)))
        # les voisins d'un bord (saut de profondeur) n'ont pas de normale fiable : on les garde seulement si leurs voisins existent
        voisins = np.zeros_like(valide); voisins[s:-s, s:-s] = (z[2 * s:, s:-s] > 0) & (z[:-2 * s, s:-s] > 0) & (z[s:-s, 2 * s:] > 0) & (z[s:-s, :-2 * s] > 0)
        valide &= voisins
        # pixels volants : au bord d'un objet, la Kinect renvoie une distance entre l'objet et le fond. On jette tout pixel
        # dont un voisin à ±2 px diffère de plus de --saut (part de la distance, défaut 3 %).
        if saut > 0:
            zz = np.where(z > 0, z, np.nan); ecart = np.zeros_like(z)
            for dy_, dx_ in ((0, 2), (0, -2), (2, 0), (-2, 0)):
                ecart = np.fmax(ecart, np.abs(np.roll(zz, (dy_, dx_), (0, 1)) - zz))
            valide &= ~(np.nan_to_num(ecart) > saut * z)
        gardes.append(float(valide.sum() / max((z > 0).sum(), 1)))
        zf = np.where(valide, z * 1000, 0).astype(np.uint16)
        prof = o3d.t.geometry.Image(o3c.Tensor(zf)).to(app); coul = o3d.t.io.read_image(couls[num]).to(app)
        ext = o3c.Tensor(np.linalg.inv(poses[k]))
        vbg.integrate(vbg.compute_unique_block_coordinates(prof, intr, ext, 1000.0, 4.0), prof, coul, intr, intr, ext, 1000.0, 4.0)
    nu = vbg.extract_point_cloud(3.0, 8000000).to_legacy()
    o3d.io.write_point_cloud(os.path.join(d, sortie + ".ply"), nu)
    leger = nu.voxel_down_sample(voxel * 1.3)
    xyz, rvb = np.asarray(leger.points) * np.array([1, -1, 1]), np.asarray(leger.colors)
    if rvb.size and rvb.max() > 1.5: rvb = rvb / 255.0
    q = np.clip(xyz * 1000, -32000, 32000).astype("<i2")
    with open(os.path.join(d, sortie + ".bin"), "wb") as f:
        f.write(struct.pack("<II", len(q), 1) + q.tobytes() + (np.clip(rvb, 0, 1) * 255).astype(np.uint8).tobytes())
    json.dump([p.tolist() for p in poses], open(os.path.join(d, "trajectoire-" + sortie + ".json"), "w"))
    json.dump([1] * len(poses), open(os.path.join(d, "etats-" + sortie + ".json"), "w"))
    json.dump(imgs, open(os.path.join(d, "images-" + sortie + ".json"), "w"))
    json.dump({"etat": "terminé", "voxel_m": voxel, "corrections": 0}, open(os.path.join(d, "progression-" + sortie + ".json"), "w"))
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import maillage
        for lisse in (False, True):
            maillage.ecrire(vbg.extract_triangle_mesh(3.0).to_legacy(), os.path.join(d, sortie), 400000, lisse)
    except Exception as e:
        print("surfaces impossibles :", repr(e)[:200], flush=True)
    res = {"incidence_max_deg": inc_max, "zmax_m": zmax, "saut": saut, "part_des_pixels_gardes_mediane": round(float(np.median(gardes)), 3), "points": len(nu.points)}
    json.dump(res, open(os.path.join(d, "filtre-" + sortie + ".json"), "w"), ensure_ascii=False)
    print(sortie, res, flush=True)


if __name__ == "__main__":
    main()
