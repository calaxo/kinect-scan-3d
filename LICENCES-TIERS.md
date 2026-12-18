# Licences des composants tiers

Le dossier `dist/` contient trois bibliothèques compilées pour Windows x64. Elles ne sont pas couvertes par la licence MIT de ce dépôt.

| Fichier | Projet | Licence | Sources |
|---|---|---|---|
| `dist/libfreenect.dll`, `dist/libfreenect_sync.dll` | [libfreenect](https://github.com/OpenKinect/libfreenect) (OpenKinect) | au choix **Apache 2.0** ou GPL v2 ; elles sont redistribuées ici sous Apache 2.0 (`licences/Apache-2.0.txt`) | branche principale du dépôt officiel, à la date de la compilation |
| `dist/libusb-1.0.dll` | [libusb](https://github.com/libusb/libusb) 1.0.27 | **LGPL 2.1** (`licences/LGPL-2.1.txt`) | archive officielle `libusb-1.0.27.7z`, binaire MinGW64 non modifié |

## Empreintes SHA-256 des fichiers fournis

```
d4cb2c01b5d68401d1d962697e62978b0ff63bfeb8a798cdd188c551440b2c0b  libfreenect.dll
483bce8956d4df86856d42315a17f58365f8ef1acc35f4d0db8c06b44415a7fd  libfreenect_sync.dll
3f050dee9fbf995bfbed2f4969131877fcd1b59bfd3afd2a767ff6844e872430  libusb-1.0.dll
```

Le commit exact de libfreenect utilisé pour cette compilation n'a pas été noté (le script clone la branche principale du jour). Une recompilation donnera donc des fichiers légèrement différents.

## Comment elles ont été produites

Le script `build-docker/build.sh` fait tout, dans un conteneur Debian :

- il télécharge l'archive officielle de libusb 1.0.27 et en reprend la DLL MinGW64 telle quelle ;
- il clone libfreenect et le compile avec mingw-w64 ;
- **une modification est apportée à libfreenect** : une fonction `sleep()` ajoutée à `platform/windows/unistd.h` (Windows n'a que `Sleep()` en millisecondes). Elle est visible dans `build-docker/build.sh` et dans `build-docker/libfreenect-mingw-sleep.patch`.

Pour remplacer ces bibliothèques par les vôtres (droit garanti par la LGPL pour libusb) : recompilez avec ce script, ou déposez vos propres DLL du même nom dans `dist/`. Le code Python les charge à l'exécution et n'y est pas lié statiquement.

## Dépendances installées à part

Elles ne sont pas redistribuées dans ce dépôt : NumPy, Pillow, Open3D, OpenCV, SciPy (installées par `pip`, voir `reconstruction/Dockerfile`).
