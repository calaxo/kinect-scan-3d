"""Kinect Xbox 360 (modèle 1414) sous Windows 11, par libfreenect + libusb, sans le SDK de Microsoft.

Préparation faite une fois avec Zadig : moteur 045E:02B0 -> WinUSB, caméra 045E:02AE -> libusbK.
Les trois DLL de dist/ sont compilées par build-docker/build.sh (mingw, dans un conteneur).

    python kinect.py profondeur [préfixe]   # une image de profondeur (PNG en niveaux + distances)
    python kinect.py couleur [préfixe]      # une image couleur
    python kinect.py infrarouge [préfixe]   # l'image infrarouge (on y voit la mire de points)
    python kinect.py incliner <degrés>      # -27 à +27
    python kinect.py led <off|vert|rouge|orange|clignote>
    python kinect.py etat                   # angle et accéléromètre

Une seule vue à la fois : profondeur et couleur ensemble saturent presque un port USB 2.0.
Inspiré de ovrsr/kinect-senses (même approche : ctypes sur libfreenect_sync).
"""
import ctypes, os, sys, time
import numpy as np
ICI = os.path.dirname(os.path.abspath(__file__))
DIST = os.path.join(ICI, "dist")
os.add_dll_directory(DIST)
lib = ctypes.CDLL(os.path.join(DIST, "libfreenect_sync.dll"))
_P, _U32 = ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)
lib.freenect_sync_get_depth.argtypes = [_P, _U32, ctypes.c_int, ctypes.c_int]
lib.freenect_sync_get_video.argtypes = [_P, _U32, ctypes.c_int, ctypes.c_int]
lib.freenect_sync_set_tilt_degs.argtypes = [ctypes.c_int, ctypes.c_int]
lib.freenect_sync_set_led.argtypes = [ctypes.c_int, ctypes.c_int]
DEPTH_11BIT, VIDEO_RGB, VIDEO_IR_8BIT = 0, 0, 2
LED = {"off": 0, "vert": 1, "rouge": 2, "orange": 3, "clignote": 4}


def _prise(f, fmt, forme, typ):
    p, ts = ctypes.c_void_p(), ctypes.c_uint32()
    r = f(ctypes.byref(p), ctypes.byref(ts), 0, fmt)
    if r != 0 or not p.value:
        raise RuntimeError("la Kinect ne renvoie pas d'image (code %s)" % r)
    n = int(np.prod(forme)) * np.dtype(typ).itemsize
    return np.frombuffer(ctypes.string_at(p.value, n), dtype=typ).reshape(forme).copy()


def profondeur(n=8):
    """Renvoie la dernière de n images brutes (11 bits, 2047 = pas de mesure)."""
    for _ in range(n):
        d = _prise(lib.freenect_sync_get_depth, DEPTH_11BIT, (480, 640), np.uint16)
    return d


def couleur(n=8):
    for _ in range(n):
        v = _prise(lib.freenect_sync_get_video, VIDEO_RGB, (480, 640, 3), np.uint8)
    return v


def infrarouge(n=8):
    for _ in range(n):
        v = _prise(lib.freenect_sync_get_video, VIDEO_IR_8BIT, (488, 640), np.uint8)
    return v


def metres(d):
    """Distance approchée (formule d'OpenKinect), NaN là où il n'y a pas de mesure."""
    m = 0.1236 * np.tan(d.astype(np.float64) / 2842.5 + 1.1863)
    m[d >= 2047] = np.nan
    return m


def arret():
    lib.freenect_sync_stop()


def main(a):
    from PIL import Image
    if not a:
        print(__doc__); return 2
    cmd, pre = a[0], (a[1] if len(a) > 1 else os.path.join(ICI, "out", a[0]))
    t = time.time()
    try:
        if cmd == "profondeur":
            d = profondeur(); ok = d < 2047; m = metres(d)
            print("image reçue en %.1f s | points mesurés : %.0f %%" % (time.time() - t, 100 * ok.mean()))
            if ok.any():
                print("le plus proche : %.2f m | médiane : %.2f m | le plus loin : %.2f m | centre : %s" % (
                    np.nanmin(m), np.nanmedian(m), np.nanmax(m), ("%.2f m" % m[240, 320]) if ok[240, 320] else "pas de mesure"))
                lo, hi = np.nanpercentile(m, 2), np.nanpercentile(m, 98)
                g = np.zeros(d.shape, np.uint8)
                g[ok] = (255 - np.clip((m[ok] - lo) / max(hi - lo, 1e-6), 0, 1) * 215).astype(np.uint8)   # proche = clair, noir = pas de mesure
                Image.fromarray(g).save(pre + ".png")
                np.save(pre + "-brut.npy", d)
                print("écrit :", pre + ".png", "et", pre + "-brut.npy")
        elif cmd == "couleur":
            v = couleur(); Image.fromarray(v).save(pre + ".png"); print("image reçue en %.1f s, écrite : %s" % (time.time() - t, pre + ".png"))
        elif cmd == "infrarouge":
            v = infrarouge(); Image.fromarray(v).save(pre + ".png"); print("image reçue en %.1f s, écrite : %s" % (time.time() - t, pre + ".png"))
        elif cmd == "incliner":
            print("code", lib.freenect_sync_set_tilt_degs(int(float(a[1])), 0))
        elif cmd == "led":
            print("code", lib.freenect_sync_set_led(LED[a[1]], 0))
        else:
            print(__doc__); return 2
    finally:
        arret()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
