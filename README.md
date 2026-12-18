# Kinect : scanner une pièce en 3D

> **English summary.** Scan a room in 3D with an Xbox 360 Kinect (model 1414) on Windows 11, without Microsoft's SDK: libfreenect + libusb through Python `ctypes`, a small local web service (live 3D point cloud, recording, JSON endpoints readable by an AI agent), and GPU reconstruction with Open3D in Docker. Includes a scan replay/editor page, calibration experiments, a point-cloud to Minecraft datapack converter, and 3D-printable mounts. Code and comments are in French. MIT licence.

Une Kinect Xbox 360 (modèle 1414) sous Windows 11, sans le SDK de Microsoft : libfreenect et libusb appelés depuis Python, un petit service web local, et la reconstruction du scan sur la carte graphique avec Open3D dans Docker.

C'est un projet personnel d'expérimentation. Une partie des scripts sont des essais, dont certains n'ont pas abouti : ils sont gardés et signalés comme tels.

## Ce que ça fait

- **Voir la Kinect en direct** dans le navigateur : nuage de points 3D, image de profondeur, image couleur, vue de dessus.
- **Enregistrer un scan** (images couleur et profondeur, accéléromètre) en déplaçant la Kinect, en la laissant balayer avec son moteur, ou en mode « statique » (la Kinect ne bouge pas, le sujet tourne).
- **Reconstruire** le scan sur la carte graphique, et suivre la reconstruction en direct, y compris depuis un téléphone.
- **Rejouer et corriger** un scan dans une page 3D autonome (sélectionner un morceau, le déplacer, recalculer).
- **Des fonctions en JSON pour un agent IA** : distance à un pixel, obstacle le plus proche, ce qui a bougé depuis une référence, inclinaison du moteur, voyant.
- **Convertir un nuage de points en datapack Minecraft** (`reconstruction/vers_minecraft.py`), sans mod.
- **Des pièces à imprimer** : plaque de fixation sur trépied et support de téléphone (`impression/`, sources FreeCAD en Python et fichiers STL).

## Matériel et logiciels

| Élément | Détail |
|---|---|
| Kinect | Xbox 360, modèle 1414, avec son alimentation et son adaptateur USB |
| PC | Windows 11, un port USB 2.0 ou 3.0 **directement sur la carte mère** (profondeur et couleur ensemble saturent presque un port USB 2.0 ; un port en façade a perdu des images) |
| Carte graphique | NVIDIA avec CUDA, pour la reconstruction (image Docker `kinect-o3d`) |
| Logiciels | Python 3 avec `numpy` et `pillow` (`pip install -r requirements.txt`), Docker Desktop avec l'accès à la carte graphique, [Zadig](https://zadig.akeo.ie/) pour les pilotes USB |

Rien n'a été essayé sous Linux ni avec une Kinect d'un autre modèle.

## Installation

1. **Pilotes USB, une seule fois, avec Zadig** : le moteur (`045E:02B0`) en **WinUSB**, la caméra (`045E:02AE`) en **libusbK**.
2. **Les trois DLL** de `dist/` (`libfreenect.dll`, `libfreenect_sync.dll`, `libusb-1.0.dll`) sont fournies compilées pour Windows x64. Pour les recompiler soi-même : `build-docker/build.sh`, à lancer dans un conteneur Debian (il télécharge libusb 1.0.27 et la branche principale de libfreenect, et applique un petit correctif pour `sleep`).
3. **Vérifier la Kinect** :
   ```
   python kinect.py etat
   python kinect.py profondeur essai
   ```
4. **L'image de reconstruction** :
   ```
   docker build -t kinect-o3d reconstruction
   ```

## Utilisation

```
python -u serveur.py 8765            # écoute sur cette machine seulement
python -u serveur.py 8765 --reseau   # écoute aussi le réseau local (voir « Sécurité »)
```

| Adresse | Pour quoi |
|---|---|
| `http://127.0.0.1:8765/` | la Kinect en direct |
| `http://127.0.0.1:8765/#scan` | le dernier scan reconstruit |
| `http://<adresse-du-PC>:8765/direct` | la reconstruction en cours et le bouton d'enregistrement, utilisable au téléphone (avec `--reseau`) |
| `http://127.0.0.1:8765/statique` | le mode statique : réglage de la boîte, aperçu, enregistrement |
| `http://127.0.0.1:8765/rejeu?dossier=<dossier>` | le rejeu-éditeur d'un scan |
| `http://127.0.0.1:8765/api/aide` | la liste de toutes les adresses |

Les scans sont enregistrés dans `scans/<date>/` (hors git).

## Sécurité

**Le service n'a ni mot de passe ni chiffrement, et c'est une caméra dans une pièce.**

- Par défaut il n'écoute que sur `127.0.0.1`. Depuis le PC lui-même, tout est permis : reconstruire (ce qui lance un conteneur Docker), corriger un scan, arrêter le service.
- `--reseau` l'ouvre au réseau local, avec une liste fermée (`OUVERT_AU_RESEAU` dans `serveur.py`) : un autre appareil peut **voir** (direct, scans, aperçu couleur), **incliner** le moteur, régler la boîte du mode statique, et **lancer ou arrêter un enregistrement**. Le reste lui est refusé. N'importe qui sur ce réseau voit donc la pièce : à n'utiliser que sur un réseau dont on connaît toutes les machines, et à couper ensuite.
- Lancer ou arrêter un enregistrement depuis un autre appareil déclenche aussi, à la fin, la reconstruction sur le PC (un conteneur Docker).
- **Limite connue** : les actions passent par de simples requêtes `GET`, sans vérification de l'origine. Une page web ouverte dans un navigateur du PC pourrait donc en déclencher une (lancer un enregistrement, arrêter le service). Ne pas laisser tourner le service en naviguant sur des sites douteux.
- **Ne jamais le placer derrière une redirection de port ou un tunnel vers Internet.**

## Les fichiers

| Fichier | Rôle |
|---|---|
| `kinect.py` | accès à la Kinect (`ctypes` sur `libfreenect_sync`), en ligne de commande aussi |
| `serveur.py` | le service : capture, enregistrement, pages, lancement des calculs |
| `balayage.py` | scan par balayage : la Kinect reste sur son pied, son moteur la fait pencher |
| `diag.py` | diagnostic de la caméra avec l'API de base de libfreenect |
| `build-docker/` | compilation des DLL (mingw, dans un conteneur) |
| `reconstruction/Dockerfile` | image `kinect-o3d` (Open3D avec CUDA, OpenCV, SciPy) |
| `reconstruction/reconstruire.py` | suivi de la caméra et fusion du modèle ; `--suivre` pour le direct, `--suite` pour un second scan |
| `reconstruction/refondre.py`, `rejeu.py` | appliquer les corrections de l'éditeur ; fabriquer la page de rejeu |
| `reconstruction/statique.py`, `balayage_reco.py` | reconstruction des modes statique et balayage |
| `reconstruction/calib_kinect.py`, `calib_focale.py`, `autocalib.py`, `deformation.py` | étalonnage et mesure des défauts du capteur |
| `reconstruction/plan_piece.py`, `equerre.py`, `geometrie.py`, `aligner_axes.py` | recaler un scan sur la géométrie de la pièce (murs d'équerre, plafond plat) |
| `reconstruction/vers_minecraft.py` | nuage de points vers datapack Minecraft |
| `reconstruction/recoller.py`, `ruban.py`, `recaler_ruban.py`, `lire_ruban.py` | essais **non concluants** (graphe de poses, ruban de LED rouge et vert comme règle), gardés pour mémoire |
| `impression/` | pièces à imprimer et damier d'étalonnage (voir ci-dessous) |

Chaque script commence par un commentaire qui dit ce qu'il fait et comment le lancer.

**Les autres scripts de `reconstruction/`** (`bruit.py`, `coin.py`, `couleurs.py`, `eclairages.py`, `etude_echantillon.py`, `jeu.py`, `loin.py`, `moteur.py`, `resolution.py`, `scene.py`, `sensibilite.py`, `angle_ecran.py`, `chercher_blocs.py`, `diff_monde.py`, `redresser_sol.py`…) sont des **études ponctuelles** faites sur les scans de l'auteur : mesures du bruit, de la couleur, du moteur, comparaison d'un monde Minecraft. Ils servent d'exemples de méthode ; plusieurs supposent des fichiers ou un montage que vous n'aurez pas.

## Les pièces à imprimer

Une plaque qui s'emboîte sous le socle de la Kinect et la fixe sur un trépied photo, avec ou sans support de téléphone. Tout est dessiné par deux scripts FreeCAD (`impression/plaque_kinect.py` et `impression/support_telephone.py`, à lancer avec `freecadcmd` depuis le dossier `impression/`) ; les fichiers STL fournis en sont la sortie.

| Fichier | Quoi |
|---|---|
| `plaque-kinect-TEST-pions-et-ergots_v5.stl` | la plaque seule (5 mm) avec ses 4 pions et ses 2 ergots : **à imprimer d'abord**, pour vérifier l'emboîtement sur votre Kinect |
| `plaque-kinect_bord-A_v5.stl`, `_bord-B_v5.stl` | la plaque, une semelle de 8 mm avec un filetage photo 1/4"-20 femelle, et une patte arrière percée pour une pince à téléphone ; A ou B selon le côté de la patte |
| `plaque-avec-support-telephone_bord-A_v5.stl`, `_bord-B_v5.stl` | la plaque avec un support de téléphone à rails (dimensionné pour un OnePlus 13 dans sa coque : cotes en tête du script) ; `support-telephone-seul_*` est le support sans la plaque |
| `vis-molette-photo.stl`, `test-filetage-photo.stl`, `eprouvette-serrage-telephone.stl` | vis 1/4"-20 à molette, et deux petites pièces d'essai (filetage, serrage du téléphone) |

- **Lancer les scripts** : depuis le dossier `impression/`, dans `freecadcmd`. `plaque_kinect.py` écrit les fichiers `plaque-kinect*`, la vis et le bloc d'essai du filetage ; `support_telephone.py` écrit `support-telephone-seul_*`, `plaque-avec-support-telephone_*` et l'éprouvette de serrage, et relit `plaque_kinect.py` pour reprendre la même plaque. Deux variables d'environnement, facultatives : `SORTIE_STL` (dossier où écrire, par défaut le dossier courant) et `KINECT_IMPRESSION` (dossier qui contient `plaque_kinect.py`, par défaut le dossier courant).
- Les cotes du support de téléphone sont celles d'un seul téléphone dans sa coque : mesurez le vôtre (largeur et épaisseur) avant d'imprimer, et commencez par l'éprouvette.
- Les fichiers `plaque-kinect_bord-*` contiennent deux volumes fermés qui se chevauchent de 0,5 mm (la plaque et ses ajouts) : le logiciel de découpe les réunit à l'impression.
- La plaque tient par emboîtement (pions et ergots), sans vis. Les ergots ont été réglés sur une seule Kinect : si l'emboîtement force ou flotte, changez `ERGOTS_RAPPROCHER` dans le script.
- La version 5 a été dessinée et vérifiée dans FreeCAD (pièces valides et fermées, mêmes dimensions que la version précédente), mais **elle n'a pas encore été imprimée**.
- Le filetage imprimé est volontairement un peu large (`JEU_FEMELLE`) : imprimez d'abord le bloc d'essai.
## Limites connues

- La reconstruction dérive sur les grands scans : les murs peuvent sortir courbés ou décalés. Plusieurs scripts du dossier `reconstruction/` sont des tentatives de correction, avec des résultats inégaux.
- La Kinect mesure mal au-delà de 4 m, à travers une vitre et sur les surfaces brillantes ou noires.
- Une seule Kinect à la fois. Un arrêt brutal du service peut bloquer la caméra : préférer `/api/arret`.
- Pas de tests automatiques.

## Licences

- Le code de ce dépôt : **MIT**, voir `LICENSE`.
- Les DLL de `dist/` viennent de projets tiers, sous leurs propres licences : voir `LICENCES-TIERS.md`.
- L'approche `ctypes` sur `libfreenect_sync` est inspirée de [ovrsr/kinect-senses](https://github.com/ovrsr/kinect-senses).
- `reconstruction/plan_piece.py` reprend la méthode de Lee et al. citée dans son en-tête.

« Kinect », « Xbox » et « Minecraft » sont des marques de Microsoft. Ce projet n'a aucun lien avec Microsoft.
