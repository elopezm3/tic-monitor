"""Assisted labelling: the machine proposes moments with sudden movement, you only answer whether each is a tic.

    .venv/bin/python revisar.py data/sesiones/<session>
    .venv/bin/python revisar.py data/sesiones/<session> --sens 0.12 40     # less sensitive: fewer moments, misses more

The proposer is deliberately "jumpy". With the default sensitivity (face 0.08, neck 30 °/s) it caught 90% of the
hand-marked tics in sessions 1–3, proposing ~29 moments/min. The tics it misses are NEVER shown to you
→ to measure how far you can trust it, label a session by hand from time to time.

For each moment you see a ~2-s loop (1 s before and after). Keys:
  o eyes · b mouth · m cheeks · r nose · c brows · n neck · x other   → it's a tic (marked at that moment)
  SPACE  not a tic (it gets saved: these "hard examples" help the model a lot)
  z  go back to the previous one     - / +  loop speed     q  save and quit (you carry on later where you left off)

Saves to the session folder: the tics in etiquetas.csv (same file as etiquetar.py) and every answer in revisados.csv.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from modelo import SENALES

TIPOS = {ord("o"): "eyes", ord("b"): "mouth", ord("m"): "cheeks", ord("r"): "nose", ord("c"): "brows", ord("n"): "neck",
         ord("x"): "other"}
CARA = [s for s in SENALES if s not in ("yaw", "pitch", "roll") and not s.startswith(("mouth", "jaw"))]


def proponer(carpeta: Path, k_cara: float = 0.08, k_cuello: float = 30) -> np.ndarray:
    """Moments of peak movement: rise of any face signal over its 5-s median, or head speed. ≥1 s apart."""
    filas = [r for r in csv.DictReader(open(carpeta / "features.csv")) if r["cara"] == "1"]
    t = np.array([float(r["t"]) for r in filas])
    X = np.array([[float(r[s]) for s in CARA] for r in filas])
    med = np.median(sliding_window_view(np.pad(X, ((75, 74), (0, 0)), mode="edge"), 150, axis=0), axis=2)
    cara = (X - med).max(1)
    ang = np.array([[float(r[k]) for k in ("yaw", "pitch", "roll")] for r in filas])
    dt = np.diff(t, prepend=t[0] - 1 / 30)
    dt[dt <= 0] = 1 / 30
    cuello = np.linalg.norm(np.diff(ang, axis=0, prepend=ang[:1]), axis=1) / dt
    s = np.maximum(cara / k_cara, cuello / k_cuello)
    elegidos = []
    for i in np.argsort(-s):
        if s[i] < 1:
            break
        if all(abs(t[i] - t[j]) >= 1.0 for j in elegidos):
            elegidos.append(i)
    return np.sort(t[elegidos])


def leer(archivo: Path, campos: tuple[str, str]) -> list[tuple[float, str]]:
    return [(float(r[campos[0]]), r[campos[1]]) for r in csv.DictReader(open(archivo))] if archivo.exists() else []


def escribir(archivo: Path, filas, campos):
    with open(archivo, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(campos)
        w.writerows(sorted(filas))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sesion")
    p.add_argument("--sens", nargs=2, type=float, default=(0.08, 30))
    a = p.parse_args()
    carpeta = Path(a.sesion)
    tiempos = np.array([float(r["t"]) for r in csv.DictReader(open(carpeta / "frames.csv"))])
    marcas = leer(carpeta / "etiquetas.csv", ("t", "tipo"))
    revisados = leer(carpeta / "revisados.csv", ("t", "decision"))
    hechos = {round(t, 3) for t, _ in revisados}
    # skip moments already answered, and the ones that already have a hand mark within ±1 s
    pendientes = [c for c in proponer(carpeta, *a.sens)
                  if round(c, 3) not in hechos and not any(abs(c - m) <= 1.0 for m, _ in marcas)]
    print(f"{len(pendientes)} moments to review ({len(revisados)} already reviewed)")
    video = cv2.VideoCapture(str(carpeta / "video.mp4"))
    total = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(tiempos))
    fps = total / tiempos[total - 1]
    velocidad, k, historial = 1.0, 0, []
    while k < len(pendientes):
        c = pendientes[k]
        ini, fin = np.searchsorted(tiempos, c - 1.0), min(np.searchsorted(tiempos, c + 1.0), total - 1)
        video.set(cv2.CAP_PROP_POS_FRAMES, ini)
        cuadros = [video.read()[1] for _ in range(ini, fin + 1)]
        tecla, j = None, 0
        while tecla is None:  # loop the clip until you answer
            f = cuadros[j % len(cuadros)]
            if f is None:
                j += 1
                continue
            vista = cv2.flip(f, 1).copy()
            ahora = tiempos[min(ini + j % len(cuadros), total - 1)]
            color = (0, 0, 255) if abs(ahora - c) < 0.15 else (0, 255, 255)
            cv2.putText(vista, f"{k + 1}/{len(pendientes)}  t={c:.1f}s  {'<< MOMENT >>' if color == (0, 0, 255) else ''}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(vista, "tic: o b m r c n x   |   SPACE not a tic   z back   q save", (10, vista.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("tic-monitor: review", vista)
            t_ = cv2.waitKey(max(1, int(1000 / (fps * velocidad)))) & 0xFF
            if t_ in TIPOS or t_ in (ord(" "), ord("z"), ord("q")):
                tecla = t_
            elif t_ in (ord("-"), ord("_")):
                velocidad = max(0.25, velocidad / 2)
            elif t_ in (ord("+"), ord("=")):
                velocidad = min(2.0, velocidad * 2)
            j += 1
        if tecla == ord("q"):
            break
        if tecla == ord("z"):
            if historial:
                ultimo = historial.pop()
                revisados = [r for r in revisados if round(r[0], 3) != round(ultimo, 3)]
                marcas = [m for m in marcas if round(m[0], 3) != round(ultimo, 3)]
                k -= 1
            continue
        decision = TIPOS.get(tecla, "not_tic")
        revisados.append((round(c, 3), decision))
        if decision != "not_tic":
            marcas.append((round(c, 3), decision))
        historial.append(c)
        k += 1
    video.release()
    cv2.destroyAllWindows()
    escribir(carpeta / "etiquetas.csv", marcas, ["t", "tipo"])
    escribir(carpeta / "revisados.csv", revisados, ["t", "decision"])
    nuevos = sum(1 for _, d in revisados if d != "not_tic")
    print(f"Reviewed {len(revisados)} moments · {nuevos} tics · {len(revisados) - nuevos} not tics · "
          f"{len(pendientes) - k} pending")
