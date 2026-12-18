"""Compare un monde Minecraft avec le datapack de construction : ce que le joueur a ajouté, retiré ou remplacé.

    python diff_monde.py <dossier_region> <construire.mcfunction>
"""
import collections, glob, io, os, struct, sys, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chercher_blocs import lire_nbt

def nom(p):
    return (p if isinstance(p, str) else (p.get("Name") or p.get("id") or p.get("") or "")).split("[")[0].replace("minecraft:", "")

def main():
    reg, fn = sys.argv[1], sys.argv[2]
    attendu = {}
    for l in open(fn):
        t = l.split()
        if len(t) >= 5 and t[0] == "setblock":
            attendu[(int(t[1]), int(t[2]), int(t[3]))] = t[4].split("[")[0].replace("minecraft:", "")
    xs, ys, zs = zip(*attendu); lo = (min(xs) - 5, min(ys) - 5, min(zs) - 5); hi = (max(xs) + 5, max(ys) + 8, max(zs) + 5)
    reel = {}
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
                bs = s.get("block_states", {}); pal = [nom(p) for p in bs.get("palette", [])]
                if pal == ["air"] or not pal: continue
                if len(pal) == 1: idx = np.zeros(4096, int)
                else:
                    bits = max(4, (len(pal) - 1).bit_length()); par = 64 // bits
                    L = bs["data"].astype(np.uint64)
                    k = np.arange(4096); idx = ((L[k // par] >> ((k % par) * bits).astype(np.uint64)) & np.uint64((1 << bits) - 1)).astype(int)
                for k in np.where(np.array(pal)[idx] != "air")[0]:
                    x = cx * 16 + k % 16; z = cz * 16 + (k // 16) % 16; y = Y * 16 + k // 256
                    if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]:
                        reel[(int(x), int(y), int(z))] = pal[idx[k]]
    sol = {p for p, b in reel.items() if p[1] <= -41}   # sol du monde plat
    ajoute = collections.Counter(); retire = collections.Counter(); change = collections.Counter()
    pos_aj = collections.defaultdict(list); pos_re = collections.defaultdict(list)
    for p, b in reel.items():
        if p in sol: continue
        a = attendu.get(p)
        if a is None or a == "light":
            if b != "light": ajoute[b] += 1; pos_aj[b].append(p)
        elif a != b: change[(a, b)] += 1; pos_aj[b].append(p)
    for p, a in attendu.items():
        if a != "light" and p not in reel: retire[a] += 1; pos_re[a].append(p)
    def boite(l):
        a = np.array(l); return f"x {a[:,0].min()}..{a[:,0].max()} y {a[:,1].min()}..{a[:,1].max()} z {a[:,2].min()}..{a[:,2].max()}"
    print("AJOUTÉS :"); [print(f"  {b:28s} {n:6d}  {boite(pos_aj[b])}") for b, n in ajoute.most_common(25)]
    print("REMPLACÉS (prévu → réel) :"); [print(f"  {a} → {b} : {n}") for (a, b), n in change.most_common(15)]
    tot = sum(retire.values()); allp = [p for l in pos_re.values() for p in l]
    print(f"RETIRÉS : {tot}", boite(allp) if allp else "")
    if allp:
        a = np.array(allp); h = collections.Counter(a[:, 1]); print("  par hauteur :", sorted(h.items())[:40])

main()
