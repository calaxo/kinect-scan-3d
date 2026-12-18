import sys, struct, numpy as np
from PIL import Image
d = sys.argv[1]; out = sys.argv[2]
ims = []
for nom in sys.argv[3:]:
    b = open(d + "/" + nom, "rb").read(); n = struct.unpack("<I", b[:4])[0]
    xyz = np.frombuffer(b, "<i2", n * 3, 8).reshape(n, 3) / 1000.0
    rvb = np.frombuffer(b, np.uint8, n * 3, 8 + n * 6).reshape(n, 3)
    # redresser : le plus grand plan horizontal (plafond/sol) = direction de plus faible variance des points
    c = xyz - xyz.mean(0); w, v = np.linalg.eigh(c.T @ c)
    haut = v[:, 0]; a = v[:, 2]; bb = np.cross(haut, a)
    u, vv, h = c @ a, c @ bb, c @ haut
    S = 70; im = np.zeros((560, 700, 3), np.uint8)
    o = np.argsort(h * np.sign(haut[1]))
    px = np.clip((u * S + 350).astype(int), 0, 699); py = np.clip((vv * S + 280).astype(int), 0, 559)
    # ne garder que la tranche médiane en hauteur (murs), pas sol ni plafond
    m = (h > np.percentile(h, 25)) & (h < np.percentile(h, 75))
    im[py[m], px[m]] = rvb[m]
    ims.append(im)
Image.fromarray(np.vstack(ims)).save(out)
