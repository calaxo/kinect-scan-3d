"""Redresse la trajectoire d'un scan avec la géométrie connue de la pièce : plafond plat, murs d'équerre.

    python geometrie.py /scans/<dossier> [--base scan] [--nom geom] [--tranche 150]

Idée : la dérive du suivi fait tourner et pencher peu à peu la pièce (le plafond « part en spirale »). Or on sait que
  - le plafond est un plan horizontal unique ;
  - les murs sont verticaux et d'équerre entre eux (dimensions connues par ailleurs).
Le scan est découpé en tranches de temps. Pour chaque tranche, on refait le nuage avec ses seules images, on y cherche
les grands plans (plafond, murs), et on calcule le petit déplacement qui remet ces plans sur ceux de la première tranche
(la référence) : bascule pour remettre le plafond horizontal et à la même hauteur, rotation autour de la verticale pour
remettre les murs dans les mêmes directions (à 90° près), puis décalage pour remettre les murs à la même place.
Les corrections sont lissées d'une tranche à l'autre (une main ne saute pas). On écrit une trajectoire corrigée
(trajectoire-<nom>.json, etats, images, progression) ; refondre.py --nom <nom> fait ensuite la fusion.
"""
import glob, json, os, sys, time
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as Rot, Slerp


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def plans(pts, n_max=7):
    """Les grands plans d'un nuage : liste de (normale unitaire, d, nombre de points) avec n·x + d = 0."""
    nu = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    nu = nu.voxel_down_sample(0.03)
    res = []
    for _ in range(n_max):
        if len(nu.points) < 1500:
            break
        (a, b, c, d), idx = nu.segment_plane(0.03, 3, 400)
        if len(idx) < 1200:
            break
        n = np.array([a, b, c]); k = np.linalg.norm(n)
        res.append((n / k, d / k, len(idx)))
        nu = nu.select_by_index(idx, invert=True)
    return res


def angle(u, v):
    return np.degrees(np.arccos(np.clip(abs(float(u @ v)), -1, 1)))


def main():
    d = sys.argv[1].rstrip("/")
    base, nom, T = arg("--base", "scan"), arg("--nom", "geom"), arg("--tranche", 150, int)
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

    def nuage(a, b):
        tous = []
        for i in range(a, b, 5):
            if etats[i] == 0:
                continue
            p = o3d.io.read_image(os.path.join(racine, origine[i][0], "depth", "%06d.png" % origine[i][1]))
            z = np.asarray(p)[vv, uu].astype(np.float64) / 1000.0
            ok = (z > 0.5) & (z < 3.5)
            c = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 1)
            tous.append(c @ poses[i][:3, :3].T + poses[i][:3, 3])
        return np.concatenate(tous) if tous else np.zeros((0, 3))

    # le « haut » du repère : opposé à la gravité de l'accéléromètre de la première image (repère caméra : bas = (−x, −y, +z))
    haut = np.array([0.0, -1.0, 0.0])
    f_acc = os.path.join(racine, origine[0][0], "accel.csv")
    if os.path.exists(f_acc):
        c = open(f_acc).readline().split(",")
        g = np.array([-float(c[2]), -float(c[3]), float(c[4])]); g /= np.linalg.norm(g)
        haut = -(poses[0][:3, :3] @ g)

    tranches = [(a, min(n, a + T)) for a in range(0, n, T)]
    infos = []
    for a, b in tranches:
        pts = nuage(a, b)
        P = plans(pts) if len(pts) > 3000 else []
        infos.append((a, b, P))
        if len(infos) % 10 == 0:
            print("plans : tranche", len(infos), "/", len(tranches), round(time.time() - t0), "s", flush=True)

    # référence : la première tranche qui voit un plafond ou un sol et au moins deux murs perpendiculaires
    def classe(P, up):
        hor = [(nn if nn @ up > 0 else -nn, dd if nn @ up > 0 else -dd, k) for nn, dd, k in P if angle(nn, up) < 25]
        ver = [(nn, dd, k) for nn, dd, k in P if angle(nn, up) > 65]
        return hor, ver
    ref = None
    for a, b, P in infos:
        hor, ver = classe(P, haut)
        perp = any(80 < angle(v1[0], v2[0]) for v1 in ver for v2 in ver)
        if hor and perp:
            ref = (a, hor, ver); break
    if ref is None:
        raise SystemExit("aucune tranche de référence (plafond + deux murs d'équerre)")
    up = ref[1][0][0]                                              # normale du plan horizontal de référence, vers le haut
    # directions de murs de référence : la normale du plus grand mur, et sa perpendiculaire horizontale
    w0 = max(ref[2], key=lambda x: x[2])[0]; w0 = w0 - up * (w0 @ up); w0 /= np.linalg.norm(w0)
    w1 = np.cross(up, w0)
    # plans de référence : hauteurs des plans horizontaux (plafond, sol), positions des murs le long de w0 et w1
    ref_h = [(-dd) for nn, dd, k in ref[1]]                        # n·x = −d : position le long de « up »
    ref_w = {0: [], 1: []}
    for nn, dd, k in ref[2]:
        for j, w in ((0, w0), (1, w1)):
            if angle(nn, w) < 15:
                s = 1 if nn @ w > 0 else -1
                ref_w[j].append(-dd * s)
    print("référence : tranche à partir de l'image", ref[0], "| plans horizontaux", [round(h, 2) for h in ref_h], "| murs", {k: [round(x, 2) for x in v] for k, v in ref_w.items()}, flush=True)

    # correction de chaque tranche
    corr = []
    for a, b, P in infos:
        G = np.identity(4); poids = 0.0
        hor, ver = classe(P, up)
        R = np.identity(3)
        if hor:
            nn = max(hor, key=lambda x: x[2])[0]
            ax = np.cross(nn, up); s = np.linalg.norm(ax)
            if s > 1e-6:
                R = Rot.from_rotvec(ax / s * np.arcsin(min(1.0, s))).as_matrix()
            poids += 1
        # rotation autour de la verticale : écart moyen des murs aux directions de référence, à 90° près
        ecarts = []
        for nn, dd, k in ver:
            m = R @ nn; m = m - up * (m @ up)
            if np.linalg.norm(m) < 0.5:
                continue
            m /= np.linalg.norm(m)
            a0 = np.degrees(np.arctan2(np.cross(w0, m) @ up, w0 @ m))
            e = ((a0 + 45) % 90) - 45
            if abs(e) < 20:
                ecarts.append((e, k))
        if ecarts:
            e = sum(x * k for x, k in ecarts) / sum(k for _, k in ecarts)
            R = Rot.from_rotvec(up * np.radians(-e)).as_matrix() @ R
            poids += 1
        G[:3, :3] = R
        # décalages : plans horizontaux remis à leur hauteur, murs remis à leur place (plan de référence le plus proche)
        t = np.zeros(3)
        if hor and ref_h:
            dh = []
            for nn, dd, k in hor:
                h = -dd  # avant rotation ; la rotation est petite, l'écart dominant est la translation
                best = min(ref_h, key=lambda r: abs(r - h))
                if abs(best - h) < 0.6:
                    dh.append(best - h)
            if dh:
                t += up * float(np.median(dh))
        for j, w in ((0, w0), (1, w1)):
            dw = []
            for nn, dd, k in ver:
                m = R @ nn
                if angle(m, w) < 15 and ref_w[j]:
                    s = 1 if m @ w > 0 else -1
                    pos = -dd * s
                    best = min(ref_w[j], key=lambda r: abs(r - pos))
                    if abs(best - pos) < 0.8:
                        dw.append(best - pos)
            if dw:
                t += w * float(np.median(dw))
        G[:3, 3] = t
        corr.append(((a + b) / 2, G, poids))

    # lissage : interpolation des corrections entre les centres de tranches qui ont pu être mesurées
    mes = [(c, G) for c, G, p in corr if p > 0]
    if len(mes) < 2:
        raise SystemExit("pas assez de tranches mesurées")
    cs = np.array([c for c, _ in mes])
    rots = Rot.from_matrix([G[:3, :3] for _, G in mes])
    trs = np.array([G[:3, 3] for _, G in mes])
    sl = Slerp(cs, rots)
    nouvelles = []
    for i in range(n):
        x = min(max(i, cs[0]), cs[-1])
        G = np.identity(4)
        G[:3, :3] = sl([x]).as_matrix()[0]
        G[:3, 3] = [np.interp(x, cs, trs[:, k]) for k in range(3)]
        # la rotation se fait autour de la caméra de référence, pas de l'origine : on corrige la position en conséquence
        nouvelles.append(G @ poses[i])
    stats = [(round(float(np.degrees(Rot.from_matrix(G[:3, :3]).magnitude())), 1), round(float(np.linalg.norm(G[:3, 3])), 2)) for _, G in mes]
    print("corrections (degrés, m) : max", max(s[0] for s in stats), "°", max(s[1] for s in stats), "m ; médiane", float(np.median([s[0] for s in stats])), "°", flush=True)

    sn = "-" + nom
    json.dump([p.tolist() for p in nouvelles], open(os.path.join(d, "trajectoire" + sn + ".json"), "w"))
    json.dump(etats[:n], open(os.path.join(d, "etats" + sn + ".json"), "w"))
    json.dump(origine[:n], open(os.path.join(d, "images" + sn + ".json"), "w"))
    p2 = dict(prog); p2["corrige_par"] = "geometrie.py (plafond plat, murs d'équerre), base " + base
    open(os.path.join(d, "progression" + sn + ".json"), "w", encoding="utf-8").write(json.dumps(p2, ensure_ascii=False))
    open(os.path.join(d, "edition" + sn + ".json"), "w", encoding="utf-8").write("[]")
    json.dump({"tranches": len(tranches), "mesurees": len(mes), "reference_image": ref[0], "corrections": stats, "duree_s": round(time.time() - t0, 1)},
              open(os.path.join(d, "geometrie" + sn + ".json"), "w"), ensure_ascii=False)
    print("fini en", round(time.time() - t0), "s :", len(mes), "tranches mesurées sur", len(tranches), flush=True)


if __name__ == "__main__":
    main()
