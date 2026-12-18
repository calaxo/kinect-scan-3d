"""Balayage : la Kinect reste sur son pied, seul son moteur la fait pencher de haut en bas pendant l'enregistrement.

    python balayage.py [--min -27] [--max 27] [--pas 2] [--attente 0.3] [--allers 2]

Démarre un enregistrement (mode « balayage » du service : aucun calcul automatique), fait monter et descendre la tête par
petits pas, revient à l'angle de départ, arrête l'enregistrement et écrit balayage.json (angles demandés et heures).
Le moteur de la Kinect est lent (une quinzaine de degrés par seconde) : par petits pas, le geste reste doux.
"""
import json, sys, time, urllib.request

H = "http://127.0.0.1:8765"


def arg(nom, defaut, typ=float):
    return typ(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def get(chemin):
    return json.loads(urllib.request.urlopen(H + chemin, timeout=10).read().decode("utf-8"))


def main():
    mini, maxi, pas, att, allers = arg("--min", -27), arg("--max", 27), arg("--pas", 2), arg("--attente", 0.3), arg("--allers", 2, int)
    depart = get("/api/scene")["inclinaison_deg"]
    get("/api/incliner?deg=%d" % mini); time.sleep(4)
    e = get("/api/enregistrer?on=1&mode=balayage"); dossier = e["dossier"]; t0 = time.time()
    time.sleep(1.0)
    journal = []
    def aller(a, b):
        sens = 1 if b > a else -1
        x = a
        while (x - b) * sens < 0:
            x = x + sens * pas
            x = max(min(x, max(a, b)), min(a, b))
            get("/api/incliner?deg=%d" % round(x)); journal.append([round(time.time() - t0, 3), x])
            time.sleep(att)
    for _ in range(allers):
        aller(mini, maxi); time.sleep(1.0)
        aller(maxi, mini); time.sleep(1.0)
    e = get("/api/enregistrer?on=0")
    get("/api/incliner?deg=%d" % round(depart))
    with open(dossier + "/balayage.json", "w", encoding="utf-8") as f:
        json.dump({"min": mini, "max": maxi, "pas": pas, "attente_s": att, "allers": allers, "consignes": journal, "angle_de_depart": depart}, f)
    print("fini :", dossier, e.get("images"), "images,", e.get("perdues"), "perdues,", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
