"""Essai du mode --suivre sans Kinect : recopie un scan existant dans un nouveau dossier à 30 images par seconde,
comme si on l'enregistrait, puis pose le fichier « fin ».   python simule_direct.py <scan source> <dossier cible> [nb images]"""
import os, shutil, sys, time
src, dst = sys.argv[1], sys.argv[2]; nb = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
os.makedirs(os.path.join(dst, "color")); os.makedirs(os.path.join(dst, "depth"))
shutil.copy(os.path.join(src, "intrinsic.json"), dst)
acc = open(os.path.join(src, "accel.csv")).read().splitlines() if os.path.exists(os.path.join(src, "accel.csv")) else []
noms = sorted(os.listdir(os.path.join(src, "color")))[:nb]; t0 = time.time()
for k, nom in enumerate(noms):
    shutil.copy(os.path.join(src, "color", nom), os.path.join(dst, "color", nom))
    shutil.copy(os.path.join(src, "depth", nom[:-4] + ".png"), os.path.join(dst, "depth", nom[:-4] + ".png"))
    if k < len(acc):
        open(os.path.join(dst, "accel.csv"), "a").write(acc[k] + "\n")
    time.sleep(max(0, t0 + (k + 1) / 30 - time.time()))
open(os.path.join(dst, "fin"), "w").write("fin")
print("simulation finie :", len(noms), "images en", round(time.time() - t0, 1), "s")
