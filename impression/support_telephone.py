"""Support de téléphone (OnePlus 13 en coque OnePlus) fusionné à la plaque du trépied Kinect (celle de plaque_kinect.py).

À lancer dans FreeCAD sans interface (freecadcmd) :   exec(open(r"...\\support_telephone.py", encoding="utf-8").read())

Le téléphone est tenu en PAYSAGE derrière la Kinect, écran tourné vers la personne qui scanne :
  - deux rails (bas et haut) le long de ses grands bords, ouverts aux deux bouts : on glisse le téléphone par le côté ;
  - côté écran, une lèvre de 4 mm sur toute la longueur ;
  - côté dos, seulement une âme centrale de 76 mm de large : le gros bloc photo (rond, près d'un bout) ne touche rien ;
  - le fond des rails ne touche le téléphone qu'aux deux bouts : les boutons (volume, marche, curseur d'alerte),
    qui sont au milieu des grands bords, ne sont jamais appuyés ;
  - une patte relie l'âme au bord arrière de la plaque, avec deux nervures.

Toutes les mesures en mm. Les seules à vérifier au pied à coulisse : LARGEUR et EPAISSEUR du téléphone dans sa coque.
"""
import os
import FreeCAD as App
import Part
import Mesh

# ---------- ce qu'il faut mesurer (téléphone DANS sa coque) ----------
LARGEUR = 80.0        # petit côté du téléphone en coque (nu : 76,5 ; estimation avec la coque OnePlus : 80, à mesurer)
EPAISSEUR = 11.5      # épaisseur en coque, prise sur les BORDS (pas sur le bloc photo) (nu : 8,5 ou 8,9 ; estimation : 11,5)
LONGUEUR = 167.0      # grand côté en coque (sert seulement à la longueur des rails) (nu : 162,9)
JEU = 0.4             # jeu de glissement de chaque côté (0,3 serré, 0,5 libre)

# ---------- forme du support ----------
PAROI = 4.0           # épaisseur des lèvres, du fond des rails et de l'âme
LEVRE = 4.0           # recouvrement de la lèvre sur le bord de l'écran
AME = 76.0            # largeur de l'âme centrale au dos du téléphone
DEGAGEMENT = 2.0      # creux du fond des rails au milieu, pour ne pas appuyer sur les boutons
APPUI = 26.0          # longueur des appuis aux deux bouts de chaque rail
ECART = 16.0          # distance entre le bord arrière de la plaque et le dos du téléphone (place pour l'arrière de la tête Kinect)
PATTE = 60.0          # largeur de la patte qui relie la plaque à l'âme
NERVURE = 22.0        # hauteur des deux nervures
COTE_ARRIERE = "Y+"   # bord de la plaque où se fixe le support : "Y+" ou "Y-" (deux versions sont fabriquées)

SORTIE = os.environ.get("SORTIE_STL", os.getcwd())
SOURCE = os.environ.get("KINECT_IMPRESSION", os.getcwd())   # dossier qui contient plaque_kinect.py


def boite(x0, x1, y0, y1, z0, z1):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, App.Vector(x0, y0, z0))


def support(bb, cote):
    """Le support seul, placé contre le bord `cote` de la plaque (bb = encombrement de la plaque)."""
    sens = 1 if cote == "Y+" else -1
    xc = (bb.XMin + bb.XMax) / 2
    z_plaque_bas, z_plaque_haut = bb.ZMin, bb.ZMin + 5.0          # la plaque fait 5 mm (relevé sur le fichier)
    y_bord = bb.YMax if sens > 0 else bb.YMin
    h, t, L = LARGEUR + 2 * JEU, EPAISSEUR + 2 * JEU, LONGUEUR + 4.0

    # repère local du téléphone : u le long du grand côté (centré), v = profondeur (0 = dos du téléphone, vers l'écran > 0),
    # w = hauteur (0 = bord bas du téléphone). Le dos du téléphone est à ECART du bord de la plaque.
    w0 = z_plaque_haut + PAROI                                     # bas du téléphone : le fond du rail repose au niveau du dessus de la plaque
    def bloc(u0, u1, v0, v1, ww0, ww1):
        if sens > 0:
            return boite(xc + u0, xc + u1, y_bord + ECART + v0, y_bord + ECART + v1, w0 + ww0, w0 + ww1)
        return boite(xc + u0, xc + u1, y_bord - ECART - v1, y_bord - ECART - v0, w0 + ww0, w0 + ww1)

    pieces = []
    # âme centrale au dos
    pieces.append(bloc(-AME / 2, AME / 2, -PAROI, 0, -PAROI, h + PAROI))
    for bas in (True, False):
        wa, wb = (-PAROI, 0) if bas else (h, h + PAROI)
        # fond du rail, creusé au milieu : appuis seulement aux deux bouts
        pieces.append(bloc(-L / 2, L / 2, -PAROI, t + PAROI, *((wa, wb - DEGAGEMENT) if bas else (wa + DEGAGEMENT, wb))))
        for s in (-1, 1):
            u0, u1 = sorted((s * (L / 2 - APPUI), s * L / 2))
            pieces.append(bloc(u0, u1, -PAROI, t + PAROI, wa, wb))
        # lèvre côté écran, sur toute la longueur
        lw0, lw1 = (-PAROI, LEVRE) if bas else (h - LEVRE, h + PAROI)
        pieces.append(bloc(-L / 2, L / 2, t, t + PAROI, lw0, lw1))
    # patte : prolonge la plaque jusqu'à l'âme, à la même hauteur que la plaque
    def patte(u0, u1, v0, v1, z0, z1):
        if sens > 0:
            return boite(xc + u0, xc + u1, y_bord - 0.5 + v0, y_bord + v1, z0, z1)
        return boite(xc + u0, xc + u1, y_bord - v1, y_bord + 0.5 - v0, z0, z1)
    pieces.append(patte(-PATTE / 2, PATTE / 2, 0, ECART, z_plaque_bas, z_plaque_haut))
    # âme prolongée vers le bas jusqu'à la patte
    pieces.append(bloc(-AME / 2, AME / 2, -PAROI, 0, z_plaque_bas - w0, -PAROI))
    # deux nervures entre la patte et l'âme (dans l'écart, derrière le socle de la Kinect)
    for s in (-1, 1):
        u = s * (PATTE / 2 - 3)
        pieces.append(patte(u - 3, u + 3, 0, ECART, z_plaque_haut, z_plaque_haut + NERVURE))
    forme = pieces[0]
    for p in pieces[1:]:
        forme = forme.fuse(p)
    return forme.removeSplitter()


def main():
    # v5 : la plaque vient de plaque_kinect.py (redessinée, pleine, avec ses ergots et ses pions)
    ns = {"LANCER": False}
    exec(open(os.path.join(SOURCE, "plaque_kinect.py"), encoding="utf-8").read(), ns)
    bb = ns["BB"]
    ns["CONTOUR"] = ns["contour_plaque"]()
    plaque = ns["plaque_native"]().fuse(ns["pions"](bb.ZMin, bb.ZMin + 5.0))
    os.makedirs(SORTIE, exist_ok=True)
    for cote in ("Y+", "Y-"):
        s = support(bb, cote)
        lettre = "A" if cote == "Y+" else "B"
        ms = Mesh.Mesh(s.tessellate(0.05))
        ms.write(os.path.join(SORTIE, "support-telephone-seul_bord-%s.stl" % lettre))
        tout = plaque.fuse(s).removeSplitter()
        mt = Mesh.Mesh(tout.tessellate(0.05))
        mt.write(os.path.join(SORTIE, "plaque-avec-support-telephone_bord-%s_v5.stl" % lettre))
        b = mt.BoundBox
        print("bord %s : valide %s, fermé %s, %.1f cm3 | ensemble %.1f x %.1f x %.1f mm" % (lettre, tout.isValid(), mt.isSolid(), tout.Volume / 1000, b.XLength, b.YLength, b.ZLength))
    # éprouvette : 20 mm de rail bas pour vérifier le serrage sur la coque avant d'imprimer le tout
    h, t = LARGEUR + 2 * JEU, EPAISSEUR + 2 * JEU
    ep = boite(0, 20, -PAROI, t + PAROI, -PAROI, 0).fuse(boite(0, 20, -PAROI, 0, 0, h + PAROI)) \
        .fuse(boite(0, 20, t, t + PAROI, -PAROI, LEVRE)).fuse(boite(0, 20, -PAROI, t + PAROI, h, h + PAROI)) \
        .fuse(boite(0, 20, t, t + PAROI, h - LEVRE, h + PAROI)).removeSplitter()
    Mesh.Mesh(ep.tessellate(0.05)).write(os.path.join(SORTIE, "eprouvette-serrage-telephone.stl"))
    print("eprouvette : rail de 20 mm, intérieur %.1f x %.1f mm" % (h, t))


main()
