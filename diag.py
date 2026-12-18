"""Diagnostic : ouvre la caméra avec l'API de base de libfreenect, journal détaillé, 12 secondes de profondeur."""
import ctypes, os, sys, time
ICI = os.path.dirname(os.path.abspath(__file__)); DIST = os.path.join(ICI, "dist"); os.add_dll_directory(DIST)
fn = ctypes.CDLL(os.path.join(DIST, "libfreenect.dll"))
class Mode(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_uint32), ("resolution", ctypes.c_int), ("fmt", ctypes.c_int32), ("bytes", ctypes.c_int32),
                ("width", ctypes.c_int16), ("height", ctypes.c_int16), ("dbpp", ctypes.c_int8), ("pbpp", ctypes.c_int8),
                ("framerate", ctypes.c_int8), ("is_valid", ctypes.c_int8)]
ctx, dev = ctypes.c_void_p(), ctypes.c_void_p()
fn.freenect_init.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
print("init", fn.freenect_init(ctypes.byref(ctx), None), flush=True)
fn.freenect_set_log_level.argtypes = [ctypes.c_void_p, ctypes.c_int]; fn.freenect_set_log_level(ctx, int(os.environ.get("NIVEAU", "5")))
fn.freenect_select_subdevices.argtypes = [ctypes.c_void_p, ctypes.c_int]; fn.freenect_select_subdevices(ctx, 0x02)   # caméra seule
fn.freenect_num_devices.argtypes = [ctypes.c_void_p]; print("appareils vus :", fn.freenect_num_devices(ctx), flush=True)
fn.freenect_open_device.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
r = fn.freenect_open_device(ctx, ctypes.byref(dev), 0); print("ouverture :", r, flush=True)
if r < 0: sys.exit(1)
n = [0]
CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
def cb(d, data, ts): n[0] += 1
cbk = CB(cb)
fn.freenect_find_depth_mode.restype = Mode; fn.freenect_find_depth_mode.argtypes = [ctypes.c_int, ctypes.c_int]
fn.freenect_set_depth_mode.argtypes = [ctypes.c_void_p, Mode]
print("mode profondeur :", fn.freenect_set_depth_mode(dev, fn.freenect_find_depth_mode(1, 0)), flush=True)
fn.freenect_set_depth_callback.argtypes = [ctypes.c_void_p, CB]; fn.freenect_set_depth_callback(dev, cbk)
fn.freenect_start_depth.argtypes = [ctypes.c_void_p]; print("démarrage :", fn.freenect_start_depth(dev), flush=True)
class TV(ctypes.Structure): _fields_ = [("s", ctypes.c_long), ("us", ctypes.c_long)]
fn.freenect_process_events_timeout.argtypes = [ctypes.c_void_p, ctypes.POINTER(TV)]
if os.environ.get("PRIO"):
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x80)  # HIGH_PRIORITY_CLASS
t = time.time(); tv = TV(0, 200000)
while time.time() - t < 12:
    r = fn.freenect_process_events_timeout(ctx, ctypes.byref(tv))
    if r < 0: print("erreur d'événements :", r, flush=True); break
print("images de profondeur reçues en 12 s :", n[0], flush=True)
fn.freenect_stop_depth.argtypes = [ctypes.c_void_p]; fn.freenect_stop_depth(dev)
fn.freenect_close_device.argtypes = [ctypes.c_void_p]; fn.freenect_close_device(dev)
fn.freenect_shutdown.argtypes = [ctypes.c_void_p]; fn.freenect_shutdown(ctx)
