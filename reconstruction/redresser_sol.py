"""Redresse l'appartement dans le monde Minecraft : chaque colonne du scan est décalée verticalement pour que le sol
(penché par la dérive du scan) tombe à une hauteur donnée, sans perdre ce qui est sous le sol. Puis pose un lino.

    python redresser_sol.py <dossier_region> <construire.mcfunction> <sortie.mcfunction>
        --plan a,b,c       sol du scan : y = a*x + b*z + c
        --sol -27          hauteur voulue du sol
        --rect 27,20,171,115   rectangle du sol (coins x0,z0,x1,z1 : les blocs d'or de l'auteur)
        --lino oak_planks,spruce_planks --bande 4

Ce qui bouge : les blocs du scan (identiques au datapack d'origine, lumières invisibles comprises) et les objets
que l'auteur a posés (tout bloc différent du datapack qui n'est pas de sa structure). Ce qui ne bouge pas et n'est jamais
écrasé : sa structure (blocs posés par lui de type andésite, pierre lisse, quartz lisse, or). Le lino ne remplace
que l'air ou des blocs venus du scan, jamais un bloc de l'auteur. Écrit une fonction Minecraft (setblock), sans rien lancer.
"""
import glob, io, os, struct, sys, zlib, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chercher_blocs import lire_nbt

STRUCTURE = {"andesite", "smooth_stone", "smooth_quartz", "gold_block"}


def arg(nom, defaut, typ=str):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def etat(p):
    if isinstance(p, str): return p if ":" in p else "minecraft:" + p
    n = p.get("Name") or p.get("id") or p.get("") or ""
    pr = p.get("Properties") or p.get("properties") or {}
    return n + ("[" + ",".join(f"{k}={v}" for k, v in sorted(pr.items())) + "]" if pr else "")


def court(s): return s.split("[")[0].replace("minecraft:", "")


def main():
    reg, fn, out = sys.argv[1], sys.argv[2], sys.argv[3]
    a, b, c = [float(v) for v in arg("--plan", "0,0,-27").split(",")]
    sol = arg("--sol", -27, int); x0, z0, x1, z1 = [int(v) for v in arg("--rect", "0,0,0,0").split(",")]
    lino = arg("--lino", "oak_planks,spruce_planks").split(","); bande = arg("--bande", 4, int)
    attendu = {}
    for l in open(fn):
        t = l.split()
        if len(t) >= 5 and t[0] == "setblock": attendu[(int(t[1]), int(t[2]), int(t[3]))] = court(t[4])
    xs, ys, zs = zip(*attendu)
    lo = (min(xs) - 4, -48, min(zs) - 4); hi = (max(xs) + 4, 46, max(zs) + 4)
    vieux = {}
    for mca in glob.glob(os.path.join(reg, "*.mca")):
        data = open(mca, "rb").read()
        if len(data) < 8192: continue
        for i in range(1024):
            off = int.from_bytes(data[4 * i:4 * i + 3], "big") * 4096
            if not off: continue
            n = struct.unpack(">i", data[off:off + 4])[0]
            ch = lire_nbt(io.BytesIO(zlib.decompress(data[off + 5:off + 4 + n])))
            cx, cz = ch["xPos"], ch["zPos"]
            if cx * 16 > hi[0] or cx * 16 + 15 < lo[0] or cz * 16 > hi[2] or cz * 16 + 15 < lo[2]: continue
            for s in ch.get("sections", []):
                Y = s["Y"]
                if Y * 16 > hi[1] or Y * 16 + 15 < lo[1]: continue
                bs = s.get("block_states", {}); pal = [etat(p) for p in bs.get("palette", [])]
                if not pal or pal == ["minecraft:air"]: continue
                if len(pal) == 1: idx = np.zeros(4096, int)
                else:
                    bits = max(4, (len(pal) - 1).bit_length()); par = 64 // bits; L = bs["data"].astype(np.uint64)
                    k = np.arange(4096); idx = ((L[k // par] >> ((k % par) * bits).astype(np.uint64)) & np.uint64((1 << bits) - 1)).astype(int)
                courts = np.array([court(p) for p in pal])
                for k in np.where(courts[idx] != "air")[0]:
                    x = cx * 16 + k % 16; z = cz * 16 + (k // 16) % 16; y = Y * 16 + k // 256
                    if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]:
                        vieux[(int(x), int(y), int(z))] = pal[idx[k]]
    fixe, mobile = {}, {}
    orig = {}
    for p, e in vieux.items():
        cb = court(e); att = attendu.get(p)
        if att is not None and att == cb:
            mobile[p] = e; orig[p] = "scan"
        elif cb in STRUCTURE:
            fixe[p] = e
        else:
            mobile[p] = e; orig[p] = "auteur"
    neuf, origine = dict(fixe), {p: "structure" for p in fixe}
    perdus = 0
    for (x, y, z), e in mobile.items():
        d = int(round(a * x + b * z + c - sol)); q = (x, y - d, z)
        if q in fixe: perdus += 1; continue
        if q in neuf and origine.get(q) == "auteur" and orig[(x, y, z)] == "scan": continue   # ses objets passent avant le scan
        neuf[q] = e; origine[q] = orig[(x, y, z)]
    n_lino = 0
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            q = (x, sol, z)
            if q in neuf and origine[q] in ("auteur", "structure"): continue
            neuf[q] = "minecraft:" + lino[((z - z0) // bande) % len(lino)]; origine[q] = "lino"; n_lino += 1
    cmds = [f"setblock {x} {y} {z} minecraft:air" for (x, y, z) in vieux if (x, y, z) not in neuf]
    cmds += [f"setblock {x} {y} {z} {e}" for (x, y, z), e in neuf.items() if vieux.get((x, y, z)) != e]
    open(out, "w").write("\n".join(cmds) + "\n")
    cpt = collections.Counter(orig.values())
    print(f"blocs lus {len(vieux)} | structure fixe {len(fixe)} | scan {cpt['scan']} | objets de l'auteur {cpt['auteur']} | "
          f"bloqués par la structure {perdus} | lino {n_lino} | commandes {len(cmds)}")


if __name__ == "__main__":
    main()
