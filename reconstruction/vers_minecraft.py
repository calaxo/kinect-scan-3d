"""Scan (nuage de points coloré) → datapack Minecraft : l'appartement en blocs, sans aucun mod.

    python vers_minecraft.py <nuage.ply> <dossier_sortie> [--bloc 0.10] [--min-points 3] [--origine 0,-60,0] [--nom appart]

1. Le nuage est mis d'aplomb (y du scan vers le bas → hauteur Minecraft vers le haut) et posé au sol (1er centile).
2. Cubes de --bloc mètres ; un cube compte s'il contient au moins --min-points points (le bruit isolé disparaît).
3. Couleur moyenne du cube → bloc le plus proche (distance dans l'espace Lab) dans une palette de blocs pleins
   (béton, laine, terre cuite, bois, pierre…).
4. Écrit un datapack : data/<nom>/function/construire.mcfunction (setblock relatifs à --origine) et effacer.mcfunction,
   plus apercu.png (vue de dessus et de face) et bilan.json.
Lancer dans le jeu ou à la console : /reload puis /function <nom>:construire
"""
import json, os, sys
import numpy as np
import open3d as o3d

PALETTE = {  # couleurs moyennes approximatives des textures vanilla
    "white_concrete": (207, 213, 214), "light_gray_concrete": (125, 125, 115), "gray_concrete": (55, 58, 62),
    "black_concrete": (8, 10, 15), "brown_concrete": (96, 60, 32), "red_concrete": (142, 33, 33),
    "orange_concrete": (224, 97, 1), "yellow_concrete": (241, 175, 21), "lime_concrete": (94, 169, 24),
    "green_concrete": (73, 91, 36), "cyan_concrete": (21, 119, 136), "light_blue_concrete": (36, 137, 199),
    "blue_concrete": (45, 47, 143), "purple_concrete": (100, 32, 156), "magenta_concrete": (169, 48, 159),
    "pink_concrete": (214, 101, 143),
    "white_wool": (234, 236, 237), "light_gray_wool": (142, 142, 135), "gray_wool": (63, 68, 72),
    "black_wool": (21, 21, 26), "brown_wool": (114, 72, 41), "red_wool": (161, 39, 35), "pink_wool": (238, 141, 172),
    "white_terracotta": (210, 178, 161), "light_gray_terracotta": (135, 107, 98), "gray_terracotta": (58, 42, 36),
    "brown_terracotta": (77, 51, 36), "terracotta": (152, 94, 68), "pink_terracotta": (162, 78, 79),
    "orange_terracotta": (162, 84, 38), "yellow_terracotta": (186, 133, 35), "red_terracotta": (143, 61, 47),
    "cyan_terracotta": (87, 91, 91), "light_blue_terracotta": (113, 109, 138), "purple_terracotta": (118, 70, 86),
    "oak_planks": (162, 131, 79), "spruce_planks": (115, 85, 49), "birch_planks": (192, 175, 121),
    "dark_oak_planks": (67, 43, 20), "smooth_stone": (159, 159, 159), "stone": (126, 126, 126),
    "andesite": (136, 136, 137), "smooth_quartz": (235, 229, 222), "snow_block": (249, 254, 254),
    "sandstone": (216, 203, 155), "deepslate": (80, 80, 82),
}


def lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def main():
    src, out = sys.argv[1], sys.argv[2]
    pas, mini, nom = arg("--bloc", 0.10), arg("--min-points", 3, int), arg("--nom", "appart", str)
    ox, oy, oz = [int(v) for v in arg("--origine", "0,-60,0", str).split(",")]
    p = o3d.io.read_point_cloud(src)
    P = np.asarray(p.points).copy(); C = np.asarray(p.colors)
    if C.max() > 1.5: C = C / 255.0
    P[:, 1] = -P[:, 1]; P[:, 2] = -P[:, 2]                # demi-tour autour de x : hauteur vers le haut SANS miroir
    # murs alignés sur les axes : orientation dominante des normales horizontales (modulo 90°)
    q = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03)
    q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
    N = np.asarray(q.normals); hor = np.abs(N[:, 1]) < 0.2
    ang = np.mod(np.arctan2(N[hor, 2], N[hor, 0]), np.pi / 2)
    h, bords = np.histogram(ang, 180, (0, np.pi / 2)); h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(7) / 7, "valid")
    a0 = -(bords[h.argmax()] + np.pi / 360)
    Ry = np.array([[np.cos(a0), 0, -np.sin(a0)], [0, 1, 0], [np.sin(a0), 0, np.cos(a0)]])
    P = P @ Ry.T
    print("rotation appliquée :", round(float(np.degrees(a0)), 1), "°")
    lo = np.percentile(P, 0.2, 0); hi = np.percentile(P, 99.8, 0)
    garde = np.all((P >= lo - 0.3) & (P <= hi + 0.3), 1); P, C = P[garde], C[garde]
    P = P - (lo - 0.3)
    ijk = np.floor(P / pas).astype(int)
    cles, inv, n = np.unique(ijk, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    somme = np.zeros((len(cles), 3)); np.add.at(somme, inv, C)
    moy = somme / n[:, None]
    ok = n >= mini; cles, moy = cles[ok], moy[ok]
    noms = list(PALETTE); labs = lab(np.array([PALETTE[k] for k in noms]))
    brut = moy.copy()
    # les scans sont sombres : on étire la luminosité (90e centile → blanc)
    moy = np.clip(moy / max(np.percentile(moy.mean(1), 90), 1e-3), 0, 1) * 235
    d = ((lab(moy)[:, None, :] - labs[None]) ** 2).sum(-1); choix = d.argmin(1)
    # --lumieres P : les cubes les plus lumineux du scan brut (P % du haut : ruban LED, lampes, écrans) deviennent des
    # blocs qui éclairent, choisis par couleur
    if "--lumieres" in sys.argv:
        part = arg("--lumieres", 1.5)
        L = brut.max(1)
        vif = L >= np.percentile(L, 100 - part)
        LUM = {"glowstone": (171, 131, 84), "shroomlight": (241, 146, 70), "ochre_froglight": (251, 245, 207),
               "verdant_froglight": (229, 244, 228), "pearlescent_froglight": (245, 240, 239), "sea_lantern": (172, 200, 190),
               "magma_block": (142, 63, 31), "crying_obsidian": (32, 10, 60), "jack_o_lantern": (214, 152, 52)}
        # teintes franches → froglights / lanternes colorées (comparaison sur la teinte, pas la clarté)
        cible = {"pearlescent_froglight": (255, 120, 230), "verdant_froglight": (110, 255, 130), "ochre_froglight": (255, 230, 120),
                 "shroomlight": (255, 140, 60), "sea_lantern": (120, 220, 255), "glowstone": (255, 200, 140),
                 "crying_obsidian": (140, 60, 255), "magma_block": (255, 60, 40)}
        cn = list(cible); cv = np.array([cible[k] for k in cn], float); cv /= np.linalg.norm(cv, axis=1, keepdims=True)
        b = brut[vif] / np.maximum(np.linalg.norm(brut[vif], axis=1, keepdims=True), 1e-6)
        lumi = np.array(cn)[(b @ cv.T).argmax(1)]
        for k in LUM:
            if k not in PALETTE: PALETTE[k] = LUM[k]
        noms = list(PALETTE)
        choix = choix.copy(); idx = np.where(vif)[0]
        for i, k in zip(idx, lumi): choix[i] = noms.index(k)
        print("blocs lumineux :", int(vif.sum()))
    fdir = os.path.join(out, "data", nom, "function"); os.makedirs(fdir, exist_ok=True)
    with open(os.path.join(out, "pack.mcmeta"), "w") as f:
        json.dump({"pack": {"pack_format": 99, "supported_formats": [48, 999], "min_format": 48, "max_format": 999,
                            "description": "Appartement scanné à la Kinect"}}, f)
    etats = [f"minecraft:{noms[c]}" for c in choix]
    extra = []
    tx, ty, tz = cles.max(0) + 1
    # --ruban : le bandeau de LED du haut (points rouges ou verts vifs près du plafond) en blocs lumineux francs
    if "--ruban" in sys.argv:
        r, g, b = brut[:, 0], brut[:, 1], brut[:, 2]; L = brut.max(1)
        haut = cles[:, 1] >= ty - int(round(arg("--bande", 0.8) / pas))
        rouge = haut & (r > 1.4 * g) & (r > 1.25 * b) & (L > 0.3)
        vert = haut & (g > 1.25 * r) & (g > 1.05 * b) & (L > 0.3)
        # chaque point du ruban devient du verre teinté ; une lumière blanche est posée juste derrière, côté mur
        # (voisin horizontal plein qui n'est pas du ruban), sinon au-dessus : vue de la pièce, la lumière passe colorée
        indice = {tuple(c): i for i, c in enumerate(cles)}
        ruban = rouge | vert
        n_lum = 0
        for i in np.where(ruban)[0]:
            etats[i] = "minecraft:red_stained_glass" if rouge[i] else "minecraft:lime_stained_glass"
            x, y, z = cles[i]; pose = False
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = indice.get((x + dx, y, z + dz))
                if j is not None and not ruban[j]:
                    etats[j] = "minecraft:sea_lantern"; pose = True; n_lum += 1; break
            if not pose:
                j = indice.get((x, y + 1, z))
                if j is not None and not ruban[j]:
                    etats[j] = "minecraft:sea_lantern"
                else:
                    extra.append(f"setblock {ox + x} {oy + y + 1} {oz + z} minecraft:sea_lantern keep")
                n_lum += 1
        print("ruban : rouge", int(rouge.sum()), "vert", int(vert.sum()), "| lumières derrière :", n_lum)
    cmds = [f"setblock {ox + i} {oy + j} {oz + k} {e}" for (i, j, k), e in zip(cles, etats)]
    # --douce N : blocs de lumière invisibles (niveau --niveau, 5 par défaut) tous les N blocs dans le vide intérieur
    if "--douce" in sys.argv:
        pasd, niv = arg("--douce", 8, int), arg("--niveau", 5, int)
        plein = np.zeros((tx, ty, tz), bool); plein[cles[:, 0], cles[:, 1], cles[:, 2]] = True
        # intérieur = entre le sol et le plafond trouvés dans la même colonne
        n_douce = 0
        for x in range(pasd // 2, tx, pasd):
            for z in range(pasd // 2, tz, pasd):
                col = np.where(plein[x, :, z])[0]
                if len(col) < 2 or col.max() - col.min() < 10: continue
                for y in range(col.min() + 4, col.max() - 2, pasd):
                    if not plein[x, y, z]:
                        extra.append(f"setblock {ox + x} {oy + y} {oz + z} minecraft:light[level={niv}] keep"); n_douce += 1
        print("lumières douces :", n_douce)
    open(os.path.join(fdir, "construire.mcfunction"), "w").write("\n".join(cmds + extra) + "\n")
    open(os.path.join(fdir, "effacer.mcfunction"), "w").write(
        f"fill {ox} {oy} {oz} {ox + tx - 1} {oy + ty - 1} {oz + tz - 1} minecraft:air\n")
    compte = {}
    for c in choix: compte[noms[c]] = compte.get(noms[c], 0) + 1
    bilan = {"blocs": len(cmds), "taille_blocs_xyz": [int(tx), int(ty), int(tz)], "bloc_m": pas, "origine": [ox, oy, oz],
             "palette": dict(sorted(compte.items(), key=lambda x: -x[1]))}
    json.dump(bilan, open(os.path.join(out, "bilan.json"), "w"), indent=1)
    try:  # aperçu : dessus et face, couleur des blocs choisis
        from PIL import Image
        rgb = np.array([PALETTE[noms[c]] for c in choix], np.uint8)
        for vue, (a, b, h) in {"dessus": (0, 2, 1), "face": (0, 1, 2)}.items():
            im = np.full((cles[:, b].max() + 1, cles[:, a].max() + 1, 3), 20, np.uint8)
            ordre = np.argsort(cles[:, h])
            im[cles[ordre, b], cles[ordre, a]] = rgb[ordre]
            if vue == "face": im = im[::-1]
            Image.fromarray(im).resize((im.shape[1] * 6, im.shape[0] * 6), Image.NEAREST).save(os.path.join(out, f"apercu-{vue}.png"))
    except Exception as e:
        print("aperçu impossible :", e)
    print(json.dumps({k: v for k, v in bilan.items() if k != "palette"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
