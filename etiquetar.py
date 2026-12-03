"""Mark your tics by hand on a recorded session (your golden set). Saves etiquetas.csv in the session folder.

    .venv/bin/python etiquetar.py data/sesiones/2026-11-23_12-30

Keys:
  space  pause / resume          a / d   back / forward 2 s
  - / +  slower / faster          , / .   frame by frame (paused)
  Tic at the current moment:  o eyes · b mouth · m cheeks · r nose · c brows/forehead · n neck/head · x other
  z  undo last mark               q  save and quit      h  show/hide the key panel

Tip: watch at 0.5x and mark the moment the tic STARTS. If you're unsure, mark it anyway with x; we review it later.
"""
import csv
import sys
from pathlib import Path

import cv2

TIPOS = {ord("o"): "eyes", ord("b"): "mouth", ord("m"): "cheeks", ord("r"): "nose", ord("c"): "brows", ord("n"): "neck", ord("x"): "other"}

carpeta = Path(sys.argv[1])
tiempos = [float(r["t"]) for r in csv.DictReader(open(carpeta / "frames.csv"))]
archivo = carpeta / "etiquetas.csv"
marcas = [(float(r["t"]), r["tipo"]) for r in csv.DictReader(open(archivo))] if archivo.exists() else []
video = cv2.VideoCapture(str(carpeta / "video.mp4"))
total = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(tiempos))
fps = len(tiempos) / tiempos[-1] if tiempos[-1] else 30
i, pausa, velocidad, frame = 0, False, 0.5, None
ayuda = True
AYUDA = ["TIC:  o eyes   m cheeks   r nose", "      c brows  n neck   b mouth   x other",
         "z undo   SPACE pause   a/d -2s/+2s", ",/. frame   -/+ speed   h hide   q SAVE"]


def recuadro(img):
    """Semi-transparent cheat sheet in the bottom-left corner."""
    alto = 18 * len(AYUDA) + 10
    y0 = img.shape[0] - alto - 8
    capa = img.copy()
    cv2.rectangle(capa, (6, y0), (330, y0 + alto), (0, 0, 0), -1)
    cv2.addWeighted(capa, 0.6, img, 0.4, 0, img)
    for k, linea in enumerate(AYUDA):
        cv2.putText(img, linea, (12, y0 + 20 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def ir_a(n: int):
    global i, frame
    i = max(0, min(total - 1, n))
    video.set(cv2.CAP_PROP_POS_FRAMES, i)
    frame = video.read()[1]


ir_a(0)
while True:
    t = tiempos[i]
    vista = cv2.flip(frame, 1).copy()
    recientes = [m for m in marcas if t - 1.5 <= m[0] <= t]
    texto = f"{int(t // 60):02d}:{t % 60:05.2f}  x{velocidad:.2g}  {'PAUSED' if pausa else ''}  marks: {len(marcas)}"
    cv2.putText(vista, texto, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    if recientes:
        cv2.putText(vista, "TIC: " + ", ".join(m[1] for m in recientes), (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if ayuda:
        recuadro(vista)
    cv2.imshow("tic-monitor: labelling", vista)
    tecla = cv2.waitKey(0 if pausa else max(1, int(1000 / (fps * velocidad)))) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord(" "):
        pausa = not pausa
    elif tecla == ord("h"):
        ayuda = not ayuda
    elif tecla in TIPOS:
        marcas.append((round(t, 3), TIPOS[tecla]))
    elif tecla == ord("z") and marcas:
        marcas.pop()
    elif tecla in (ord("-"), ord("_")):
        velocidad = max(0.125, velocidad / 2)
    elif tecla in (ord("+"), ord("=")):
        velocidad = min(2.0, velocidad * 2)
    elif tecla == ord("a"):
        ir_a(i - int(2 * fps))
        continue
    elif tecla == ord("d"):
        ir_a(i + int(2 * fps))
        continue
    elif tecla == ord(","):
        ir_a(i - 1)
        continue
    elif tecla == ord("."):
        ir_a(i + 1)
        continue
    if not pausa:
        if i + 1 >= total:
            pausa = True
        else:
            i += 1
            frame = video.read()[1]

video.release()
cv2.destroyAllWindows()
with open(archivo, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "tipo"])
    w.writerows(sorted(marcas))
minutos = tiempos[total - 1] / 60
print(f"{len(marcas)} tics saved in {archivo.name} · {len(marcas) / max(minutos, 0.01):.1f} tics/min")
