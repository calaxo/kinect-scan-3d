"""Plaque Kinect pour le kit perche + trépied : pas photo femelle dessous, patte arrière pour la pince à téléphone du kit.

À lancer dans FreeCAD sans interface (freecadcmd) :   exec(open(r"...\\plaque_kinect.py", encoding="utf-8").read())

Pièces (PETG) :
  plaque-kinect_bord-A.stl / _bord-B.stl
      la plaque, qui s'emboîte sous le socle de la Kinect
      + une semelle de 8 mm dessous, avec un filetage photo 1/4"-20 FEMELLE imprimé au centre (sur le trépied ou la perche du kit)
      + derrière, une patte verticale percée : la pince à ressort du kit s'y fixe par son trou du dos, téléphone en paysage,
        écran vers la personne qui scanne. Deux versions selon le bord de la plaque qui est l'arrière.
  vis-molette-photo.stl
      une vis 1/4"-20 imprimée à molette, qui traverse la patte et se visse dans le dos de la pince du kit.
  test-filetage-photo.stl
      un petit bloc avec le même filetage femelle : à imprimer d'abord et essayer sur la vis du trépied du kit.

Imprimer la plaque à plat (semelle sur le plateau, sans support), la vis tête en bas.
Le filetage imprimé est volontairement un peu large (JEU_FEMELLE) : si le test est trop serré, augmenter ; trop lâche, diminuer.
v5 (18/12/2026) : la plaque n'est plus chargée depuis un fichier. Elle est redessinée ici : son contour (CONTOUR_PTS)
extrudé sur 5 mm, pleine (plus aucun trou de vis), avec ses deux ergots. La pièce de test est un seul solide ; les grandes
pièces contiennent deux volumes fermés (plaque et ajouts) qui se chevauchent de 0,5 mm, réunis par le logiciel de découpe.
Fichiers écrits : plaque-kinect-TEST-pions-et-ergots_v5.stl, plaque-kinect_bord-A_v5.stl, plaque-kinect_bord-B_v5.stl,
vis-molette-photo.stl, test-filetage-photo.stl.
Lancer depuis le dossier où écrire les fichiers, ou régler la variable d'environnement SORTIE_STL.
"""
import math
import os
import FreeCAD as App
import Part
import Mesh

SORTIE = os.environ.get("SORTIE_STL", os.getcwd())

# ---------- filetage photo 1/4"-20 UNC ----------
D_NOMINAL = 6.35      # diamètre nominal (mm)
PAS = 25.4 / 20       # 1,27 mm
JEU_FEMELLE = 0.45    # surcote du filetage femelle, sur le diamètre
JEU_MALE = 0.25       # sous-cote de la vis imprimée, sur le diamètre

# ---------- semelle et patte ----------
SEMELLE = 8.0         # épaisseur ajoutée sous la plaque (profondeur du filetage femelle)
ECART = 15.0          # du bord arrière de la plaque à la face avant de la patte (place pour l'arrière de la tête Kinect)
PATTE_LARGEUR = 44.0
PATTE_EPAISSEUR = 7.0
HAUTEUR_TROU = 50.0   # hauteur du trou de la pince au-dessus du dessus de la plaque (téléphone de 80 mm centré : bas à ~10 mm)
PATTE_HAUT = 66.0     # hauteur de la patte au-dessus du dessus de la plaque
TROU_PINCE = 6.9      # trou lisse pour la vis à molette
NERVURE = 6.0         # épaisseur des deux nervures
PONT_DESSOUS = 15.0   # longueur dont le pont rentre sous la plaque, soudé à la semelle (0 dans la 1re version : patte fragile)
# v3 (retour de l'auteur sur la v1 imprimée)
ERGOTS_RAPPROCHER = 1.5   # les deux ergots de la première version étaient 1,5 mm trop écartés pour le socle de sa Kinect
ARCHE_LARGEUR = 21.0      # ouverture dans la patte pour la prise du câble et la ferrite (rien en v1) : ferrite Ø 13, prise 17 mm en diagonale (mesuré par l'auteur)
ARCHE_HAUT = 27.0         # hauteur de l'ouverture au-dessus du dessus de la plaque (haut en demi-cercle)
RAYON_PONT = 6.0          # coins arrondis du pont, vus de dessus
CHANFREIN_SEMELLE = 2.0   # la semelle suit le contour de la plaque et s'amincit de 2 mm vers le bas (bord adouci)
# v4 (l'auteur) : les 4 gros trous de vis sont bouchés et remplacés, à leur place exacte, par des pions coniques
# qui entrent dans le socle de la Kinect (la première plaque se vissait ; celle-ci s'emboîte)
PION_BAS = 2.30           # diamètre du pion à sa base (marges déjà comprises, mesuré par l'auteur)
PION_HAUT = 1.40          # diamètre du bout (cône) ; ❓ choisi arbitrairement ; la consigne disait seulement « en forme de cône »
PION_HAUTEUR = 3.0        # hauteur au-dessus du dessus de la plaque

# emplacement des 4 pions (v4), au centre des anciens gros trous de vis ; la plaque v5 n'a plus aucun trou
TROUS = [((655.28, 11.47), 5.4), ((723.0, 11.49), 5.4), ((655.24, 30.68), 5.4), ((723.01, 30.66), 5.4)]
CENTRE = (689.06, 20.86)

# ---------- la plaque (v5) : redessinée, plus de fichier chargé ----------
class BB:
    """Encombrement de la plaque (mm), dans le repère d'origine du modèle."""
    XMin, XMax, YMin, YMax, ZMin = 649.8558, 728.4417, -11.1521, 53.3294, 30.0


EPAISSEUR_PLAQUE = 5.0
# contour extérieur de la plaque, vu de dessus : 91 points, reliés par une courbe lisse fermée
CONTOUR_PTS = [(679.87, -11.113), (675.71, -11.014), (672.601, -10.866), (670.192, -10.681), (667.391, -10.354), (665.6, -10.056), (663.352, -9.546),
               (661.818, -9.079), (660.036, -8.37), (658.769, -7.721), (657.354, -6.798), (656.14, -5.782), (654.988, -4.543), (654.031, -3.225),
               (653.18, -1.731), (652.398, 0.038), (651.848, 1.635), (651.204, 4.097), (650.823, 6.068), (650.408, 9.04), (650.182, 11.425),
               (649.954, 15.412), (649.868, 18.927), (649.927, 25.982), (650.08, 29.301), (650.355, 32.65), (650.633, 34.895), (651.118, 37.679),
               (651.562, 39.547), (652.231, 41.689), (652.838, 43.193), (653.687, 44.842), (654.493, 46.076), (655.635, 47.453), (656.62, 48.39),
               (657.959, 49.399), (659.356, 50.216), (660.881, 50.908), (662.656, 51.525), (664.485, 52.002), (666.837, 52.447), (668.717, 52.704),
               (671.64, 52.978), (674.156, 53.127), (677.579, 53.246), (682.364, 53.315), (700.763, 53.245), (704.714, 53.099), (707.186, 52.937),
               (709.937, 52.661), (712.583, 52.255), (714.257, 51.898), (716.37, 51.293), (717.796, 50.752), (719.56, 49.879), (720.749, 49.116),
               (722.109, 48.003), (723.059, 47.017), (724.102, 45.652), (724.974, 44.188), (725.729, 42.563), (726.425, 40.621), (726.977, 38.59),
               (727.506, 35.921), (727.817, 33.745), (728.149, 30.306), (728.37, 25.977), (728.437, 22.368), (728.404, 17.477), (728.294, 14.269),
               (728.06, 10.755), (727.684, 7.421), (727.346, 5.347), (726.77, 2.759), (726.259, 1.043), (725.497, -0.928), (724.81, -2.314),
               (723.869, -3.811), (722.985, -4.924), (721.733, -6.165), (720.653, -7.008), (718.996, -8.011), (717.693, -8.619), (715.946, -9.254),
               (714.155, -9.746), (712.075, -10.169), (709.535, -10.532), (707.554, -10.73), (704.081, -10.953), (700.824, -11.067),
               (696.007, -11.138)]
# deux ergots sur le dessus, au milieu des petits côtés : un montant de 2,1 mm et un nez de 1 mm tourné vers l'extérieur
ERGOT_Y = (17.84, 24.34)       # le long du bord
ERGOT_MONTANT = 2.1            # largeur du montant
ERGOT_HAUT = 5.2               # hauteur au-dessus de la plaque
ERGOT_NEZ = (1.0, 3.2)         # dépassement du nez, hauteur de son dessous au-dessus de la plaque
ERGOT_X_GAUCHE = 652.62        # face extérieure du montant gauche, avant rapprochement (le droit : 725.72)
ERGOT_X_DROIT = 725.72


def filet(r_ext, longueur, sens_male=True):
    """Solide fileté (vis) de rayon extérieur r_ext, axe Z, de z=0 à z=longueur.
    Profil trapézoïdal (60°, hauteur 0,6 pas), balayé sur une hélice : la forme sert telle quelle pour la vis,
    et comme outil de perçage (agrandie de JEU_FEMELLE) pour le trou femelle."""
    h = 0.6 * PAS
    r_int = r_ext - h
    noyau = Part.makeCylinder(r_int + 0.01, longueur)
    helice = Part.makeHelix(PAS, longueur + PAS, r_int - 0.02, 0)
    helice.translate(App.Vector(0, 0, -PAS / 2))
    demi_base, demi_haut = 0.42 * PAS, 0.08 * PAS
    pts = [App.Vector(r_int - 0.02, 0, -demi_base), App.Vector(r_ext, 0, -demi_haut),
           App.Vector(r_ext, 0, demi_haut), App.Vector(r_int - 0.02, 0, demi_base)]
    profil = Part.makePolygon(pts + [pts[0]])
    balai = Part.Wire(helice)
    tube = balai.makePipeShell([profil], True, True)
    forme = noyau.fuse(tube)
    # on coupe net aux deux bouts
    forme = forme.common(Part.makeCylinder(r_ext + 1, longueur))
    return forme.removeSplitter()


def boite(x0, x1, y0, y1, z0, z1):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, App.Vector(x0, y0, z0))


CONTOUR = None   # contour de la plaque (courbe fermée lisse dans le plan XY), construit dans main()


def contour_plaque():
    """Contour extérieur de la plaque : courbe fermée lisse (B-spline) passant par CONTOUR_PTS."""
    bs = Part.BSplineCurve()
    bs.interpolate([App.Vector(x, y, 0) for x, y in CONTOUR_PTS], PeriodicFlag=True)
    return Part.Wire(bs.toShape())


def plaque_native():
    """La plaque : le contour extrudé sur EPAISSEUR_PLAQUE, pleine, plus les deux ergots rapprochés de ERGOTS_RAPPROCHER."""
    z0, z1 = BB.ZMin, BB.ZMin + EPAISSEUR_PLAQUE
    forme = Part.Face(CONTOUR).extrude(App.Vector(0, 0, EPAISSEUR_PLAQUE))
    forme.translate(App.Vector(0, 0, z0))
    d = ERGOTS_RAPPROCHER / 2
    for x_ext, s in ((ERGOT_X_GAUCHE + d, 1), (ERGOT_X_DROIT - d, -1)):     # s : sens du montant, vers le centre
        y0, y1 = ERGOT_Y
        z_nez, z_haut = z1 + ERGOT_NEZ[1], z1 + ERGOT_HAUT
        profil = [(x_ext, z1 - 0.3), (x_ext + s * ERGOT_MONTANT, z1 - 0.3), (x_ext + s * ERGOT_MONTANT, z_haut),
                  (x_ext, z_haut), (x_ext - s * ERGOT_NEZ[0], z_nez), (x_ext, z_nez)]
        fil = Part.makePolygon([App.Vector(x, y0, z) for x, z in profil + [profil[0]]])
        forme = forme.fuse(Part.Face(fil).extrude(App.Vector(0, y1 - y0, 0)))
    return forme.removeSplitter()


def niveau(fil, decalage, z):
    w = fil.makeOffset2D(decalage) if decalage else fil.copy()
    w.translate(App.Vector(0, 0, z))
    return w


def coins_ronds(forme, rayon, garder):
    """Arrondit les arêtes verticales de forme que garder(arête) accepte ; laisse tel quel si l'arrondi échoue."""
    aretes = [e for e in forme.Edges if abs(e.Vertexes[0].Point.z - e.Vertexes[-1].Point.z) > 1 and
              abs(e.Vertexes[0].Point.x - e.Vertexes[-1].Point.x) < 1e-6 and abs(e.Vertexes[0].Point.y - e.Vertexes[-1].Point.y) < 1e-6 and garder(e)]
    try:
        return forme.makeFillet(rayon, aretes) if aretes else forme
    except Exception as x:
        print("arrondi impossible :", x)
        return forme


def ajouts(bb, outil_femelle, cote):
    sens = 1 if cote == "Y+" else -1
    z_bas, z_haut = bb.ZMin, bb.ZMin + 5.0                    # la plaque fait 5 mm d'épaisseur
    # semelle : suit le contour de la plaque (v3 ; la v1 était un pavé), 8 mm sous elle, chevauchement de 0,5 mm ;
    # elle s'amincit de CHANFREIN_SEMELLE vers le bas sur ses 2 derniers millimètres (bord adouci)
    semelle = Part.makeLoft([niveau(CONTOUR, -0.3 - CHANFREIN_SEMELLE, z_bas - SEMELLE), niveau(CONTOUR, -0.3, z_bas - SEMELLE + 2.0),
                             niveau(CONTOUR, -0.3, z_bas + 0.5)], True, True)
    # v5 : la semelle est pleine (les 3 petits trous de vis de l'ancienne plaque ne servaient plus)
    taraud = outil_femelle.copy()
    taraud.translate(App.Vector(CENTRE[0], CENTRE[1], z_bas - SEMELLE - 0.01))
    semelle = semelle.cut(taraud)
    # chanfrein d'entrée du filetage
    semelle = semelle.cut(Part.makeCone(D_NOMINAL / 2 + 1.0, D_NOMINAL / 2 - 0.3, 1.3, App.Vector(CENTRE[0], CENTRE[1], z_bas - SEMELLE - 0.01)))

    # patte : pont horizontal (semelle + plaque) jusqu'à la patte verticale, puis la patte, puis deux nervures
    xc = CENTRE[0]
    y_bord = bb.YMax if sens > 0 else bb.YMin
    def y(a, b):
        return (y_bord + a, y_bord + b) if sens > 0 else (y_bord - b, y_bord - a)
    pieces = [semelle]
    # Pont. 1re version (imprimée) : il ne chevauchait la plaque que de 0,5 mm, et la semelle s'arrêtait 3 mm avant
    # le bord : 2,5 mm de vide sous la plaque, la patte ne tenait que par le bord de la plaque (vu par l'auteur sur la pièce).
    # Maintenant : sous la plaque, le pont rentre de PONT_DESSOUS mm dans la semelle ; à hauteur de la plaque, il mord de 2 mm.
    y_loin = y_bord + sens * (ECART + PATTE_EPAISSEUR)
    loin = lambda e: abs(e.Vertexes[0].Point.y - y_loin) < 1e-6
    pieces.append(coins_ronds(boite(xc - PATTE_LARGEUR / 2, xc + PATTE_LARGEUR / 2, *y(-PONT_DESSOUS, ECART + PATTE_EPAISSEUR), z_bas - SEMELLE, z_bas + 0.5), RAYON_PONT, loin))
    pieces.append(coins_ronds(boite(xc - PATTE_LARGEUR / 2, xc + PATTE_LARGEUR / 2, *y(-2.0, ECART + PATTE_EPAISSEUR), z_bas, z_haut), RAYON_PONT, loin))
    # patte (v3) : profil vu de face = rectangle surmonté d'un demi-cercle (haut arrondi, comme les courbes de la Kinect),
    # percée du trou de la pince et d'une arche pour la prise du câble et sa ferrite
    def profil_arrondi(x0, x1, z0, z1):
        """face dans le plan XZ (y = 0) : rectangle de x0 à x1, de z0 à z1, dont le haut est un demi-cercle"""
        r = (x1 - x0) / 2; zc = z1 - r; xm = (x0 + x1) / 2
        A, B, C, E = App.Vector(x0, 0, z0), App.Vector(x1, 0, z0), App.Vector(x1, 0, zc), App.Vector(x0, 0, zc)
        arc = Part.Arc(C, App.Vector(xm, 0, z1), E).toShape()
        return Part.Face(Part.Wire([Part.LineSegment(A, B).toShape(), Part.LineSegment(B, C).toShape(), arc, Part.LineSegment(E, A).toShape()]))
    y_av = y_bord + sens * ECART
    face = profil_arrondi(xc - PATTE_LARGEUR / 2, xc + PATTE_LARGEUR / 2, z_bas - SEMELLE, z_haut + PATTE_HAUT)
    patte = face.extrude(App.Vector(0, sens * PATTE_EPAISSEUR, 0)); patte.translate(App.Vector(0, y_av, 0))
    arche = profil_arrondi(xc - ARCHE_LARGEUR / 2, xc + ARCHE_LARGEUR / 2, z_haut - 0.01, z_haut + ARCHE_HAUT)
    arche = arche.extrude(App.Vector(0, sens * (PATTE_EPAISSEUR + 4), 0)); arche.translate(App.Vector(0, y_av - sens * 2, 0))
    patte = patte.cut(arche)
    axe = App.Vector(0, sens, 0)
    y_trou = y_bord + sens * (ECART - 1)
    patte = patte.cut(Part.makeCylinder(TROU_PINCE / 2, PATTE_EPAISSEUR + 2, App.Vector(xc, y_trou, z_haut + HAUTEUR_TROU), axe))
    pieces.append(patte)
    for s in (-1, 1):
        x0 = xc + s * (PATTE_LARGEUR / 2 - NERVURE / 2)
        # nervure triangulaire entre le pont et la face avant de la patte
        p0 = App.Vector(x0 - NERVURE / 2, y_bord + sens * 0.0, z_haut)
        tri = Part.makePolygon([App.Vector(0, 0, 0), App.Vector(0, sens * ECART, 0), App.Vector(0, sens * ECART, 30), App.Vector(0, 0, 0)])
        face = Part.Face(tri)
        nerv = face.extrude(App.Vector(NERVURE, 0, 0))
        nerv.translate(p0)
        pieces.append(nerv)
    pieces.append(pions(z_bas, z_haut))
    forme = pieces[0]
    for p in pieces[1:]:
        forme = forme.fuse(p)
    return forme.removeSplitter()


def pions(z_bas, z_haut):
    """Les 4 pions coniques qui entrent dans le socle de la Kinect (le petit cylindre dessous les ancre dans la plaque)."""
    forme = None
    for (x, y), d in TROUS:
        if d < 5:
            continue
        bouchon = Part.makeCylinder(d / 2 + 0.15, z_haut - z_bas + 0.5, App.Vector(x, y, z_bas - 0.5))   # chevauche la plaque
        cone = Part.makeCone(PION_BAS / 2, PION_HAUT / 2, PION_HAUTEUR + 0.3, App.Vector(x, y, z_haut - 0.3))
        p = bouchon.fuse(cone)
        forme = p if forme is None else forme.fuse(p)
    return forme.removeSplitter()


def main():
    os.makedirs(SORTIE, exist_ok=True)
    global CONTOUR
    bb = BB
    CONTOUR = contour_plaque()
    plaque = plaque_native()
    print("plaque : valide", plaque.isValid(), "| %.1f cm3" % (plaque.Volume / 1000))
    # pièce de test : la plaque seule (5 mm, sans semelle ni patte), avec les pions et les deux ergots,
    # pour essayer l'emboîtement sur la Kinect avant la grande pièce
    test = plaque.fuse(pions(bb.ZMin, bb.ZMin + EPAISSEUR_PLAQUE)).removeSplitter()
    mt = Mesh.Mesh(test.tessellate(0.02))
    mt.write(os.path.join(SORTIE, "plaque-kinect-TEST-pions-et-ergots_v5.stl"))
    print("test : valide", test.isValid(), "fermé", mt.isSolid(), "| pièce %.1f x %.1f x %.1f mm" % (mt.BoundBox.XLength, mt.BoundBox.YLength, mt.BoundBox.ZLength))
    outil = filet(D_NOMINAL / 2 + JEU_FEMELLE / 2, SEMELLE + 0.02)
    print("outil de filetage femelle : valide", outil.isValid())
    for cote in ("Y+", "Y-"):
        lettre = "A" if cote == "Y+" else "B"
        # La fusion en un seul solide de la plaque et des ajouts sort invalide (la semelle suit le même contour, à 0,3 mm près).
        # Le fichier contient donc deux enveloppes fermées qui se chevauchent de 0,5 mm ; le logiciel de découpe les réunit.
        a = ajouts(bb, outil, cote)
        ma = Mesh.Mesh(a.tessellate(0.03))
        m = Mesh.Mesh(plaque.tessellate(0.03))
        m.addMesh(ma)
        m.write(os.path.join(SORTIE, "plaque-kinect_bord-%s_v5.stl" % lettre))
        b = m.BoundBox
        print("bord %s : ajouts valides %s, fermés %s, %.1f cm3 | pièce %.1f x %.1f x %.1f mm" % (lettre, a.isValid(), ma.isSolid(), a.Volume / 1000, b.XLength, b.YLength, b.ZLength))

    # vis à molette : molette Ø22 x 7 mm (8 encoches), tige filetée de 13 mm (patte 7 mm + 6 mm dans la pince)
    molette = Part.makeCylinder(11, 7)
    for i in range(8):
        a = 2 * math.pi * i / 8
        molette = molette.cut(Part.makeCylinder(2.2, 9, App.Vector(11.6 * math.cos(a), 11.6 * math.sin(a), -1)))
    tige = filet(D_NOMINAL / 2 - JEU_MALE / 2, 13.0)
    tige.translate(App.Vector(0, 0, 7))
    vis = molette.fuse(tige).removeSplitter()
    Mesh.Mesh(vis.tessellate(0.03)).write(os.path.join(SORTIE, "vis-molette-photo.stl"))
    print("vis : valide", vis.isValid(), "| %.1f cm3" % (vis.Volume / 1000))

    # test de filetage : bloc 18 x 18 x 9,5 mm avec le même trou femelle borgne de 8 mm que la plaque
    bloc = Part.makeBox(18, 18, SEMELLE + 1.5, App.Vector(-9, -9, 0))      # trou borgne, comme sur la plaque
    t = outil.copy()
    t.translate(App.Vector(0, 0, -0.01))
    bloc = bloc.cut(t).cut(Part.makeCone(D_NOMINAL / 2 + 1.0, D_NOMINAL / 2 - 0.3, 1.3, App.Vector(0, 0, -0.01)))
    Mesh.Mesh(bloc.tessellate(0.03)).write(os.path.join(SORTIE, "test-filetage-photo.stl"))
    print("test de filetage : valide", bloc.isValid())


if globals().get("LANCER", True):
    main()
