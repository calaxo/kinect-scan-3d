"""Cherche des blocs dans les fichiers de région d'un monde Minecraft (lecture seule, sans lancer le jeu).

    python chercher_blocs.py <dossier_region> minecraft:gold_block [minecraft:emerald_block ...]

Lit chaque chunk (.mca : zlib + NBT), décode les palettes de sections et affiche les coordonnées trouvées,
groupées par type de bloc.
"""
import glob, io, os, struct, sys, zlib
import numpy as np


def lire_nbt(f):
    def nom():
        n = struct.unpack(">H", f.read(2))[0]; return f.read(n).decode("utf-8", "replace")

    def val(t):
        if t == 1: return struct.unpack(">b", f.read(1))[0]
        if t == 2: return struct.unpack(">h", f.read(2))[0]
        if t == 3: return struct.unpack(">i", f.read(4))[0]
        if t == 4: return struct.unpack(">q", f.read(8))[0]
        if t == 5: return struct.unpack(">f", f.read(4))[0]
        if t == 6: return struct.unpack(">d", f.read(8))[0]
        if t == 7: n = struct.unpack(">i", f.read(4))[0]; return f.read(n)
        if t == 8: return nom()
        if t == 9:
            tt, n = struct.unpack(">bi", f.read(5)); return [val(tt) for _ in range(n)]
        if t == 10:
            d = {}
            while True:
                tt = struct.unpack(">b", f.read(1))[0]
                if tt == 0: return d
                k = nom(); d[k] = val(tt)
        if t == 11: n = struct.unpack(">i", f.read(4))[0]; return np.frombuffer(f.read(4 * n), ">i4")
        if t == 12: n = struct.unpack(">i", f.read(4))[0]; return np.frombuffer(f.read(8 * n), ">i8")
        raise ValueError(t)
    t = struct.unpack(">b", f.read(1))[0]; nom(); return val(t)


def main():
    reg, cibles = sys.argv[1], set(a for a in sys.argv[2:] if not a.startswith("--"))
    trouve = {c: [] for c in cibles}
    for mca in glob.glob(os.path.join(reg, "*.mca")):
        data = open(mca, "rb").read()
        if len(data) < 8192: continue
        for i in range(1024):
            off = int.from_bytes(data[4 * i:4 * i + 3], "big") * 4096
            if not off: continue
            n, comp = struct.unpack(">ib", data[off:off + 5])
            brut = data[off + 5:off + 4 + n]
            if comp != 2: continue
            ch = lire_nbt(io.BytesIO(zlib.decompress(brut)))
            cx, cz = ch.get("xPos"), ch.get("zPos")
            for s in ch.get("sections", []):
                bs = s.get("block_states", {}); pal = bs.get("palette", [])
                noms = [(p if isinstance(p, str) else (p.get("Name") or p.get("id") or p.get("") or "")).split("[")[0] for p in pal]
                if not cibles & set(noms): continue
                if len(pal) == 1:
                    idx = np.zeros(4096, int)
                else:
                    bits = max(4, (len(pal) - 1).bit_length()); par = 64 // bits
                    longs = bs["data"].astype(np.uint64)
                    idx = np.array([(int(longs[k // par]) >> ((k % par) * bits)) & ((1 << bits) - 1) for k in range(4096)])
                for j, nm in enumerate(noms):
                    if nm in cibles:
                        for k in np.where(idx == j)[0]:
                            y = s["Y"] * 16 + k // 256; z = cz * 16 + (k // 16) % 16; x = cx * 16 + k % 16
                            trouve[nm].append((x, int(y), z))
    for c, l in trouve.items():
        print(c, len(l), [tuple(int(v) for v in p) for p in (sorted(l) if "--tout" in sys.argv else sorted(l)[:60])])


if __name__ == "__main__":
    main()
