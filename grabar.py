"""Records a session from the webcam into data/sesiones/<date-time>/ (video + per-frame timestamps).

    .venv/bin/python grabar.py              # 5 minutes, built-in camera
    .venv/bin/python grabar.py --min 10     # 10 minutes
    .venv/bin/python grabar.py --cam 1      # another camera (e.g. the iPhone via Continuity Camera)
    .venv/bin/python grabar.py --min 3 --guia cheeks brows nose   # GUIDE mode for SIMULATED tics: one type per minute,
                                                                    # a prompt every 6 s (--cada); the session is saved as simulated

When it finishes it extracts the numbers (features.csv) by itself and gives you the command to label.

First you see a PREVIEW: check it is the right camera (c = change camera), and press SPACE to start recording.
Work normally while it records. Don't try to hold your tics back: we want real data. Press q to stop early.
The video never leaves this Mac (data/ is in .gitignore).
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("--min", type=float, default=5)
p.add_argument("--cam", type=int, default=0)
p.add_argument("--guia", nargs="+", help="guide mode (simulated tics): tic types, one per minute")
p.add_argument("--cada", type=float, default=6, help="guide mode: seconds between prompts")
a = p.parse_args()

def abrir(i: int):
    """Opens camera i and waits for its first frame (it can take a moment). Returns (cam, frame) or (None, None)."""
    c = cv2.VideoCapture(i)
    if not c.isOpened():
        return None, None
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(30):
        ok, f = c.read()
        if ok and f is not None:
            return c, f
        time.sleep(0.1)
    c.release()
    return None, None


# Preview BEFORE recording: the camera number changes when the iPhone is nearby (Continuity Camera),
# so you confirm it's the right one. Nothing is saved until you press space.
indice = a.cam
cam, frame = abrir(indice)
if cam is None:
    indice = 1 - min(a.cam, 1)  # if the requested one doesn't exist, try the other (0 <-> 1)
    cam, frame = abrir(indice)
if cam is None:
    raise SystemExit("Couldn't open any camera. Check System Settings > Privacy & Security > Camera for your Terminal.")
while True:
    vista = cv2.flip(frame, 1)
    cv2.putText(vista, f"Camera {indice}: SPACE = record {a.min:g} min · c = change camera · q = cancel", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.imshow("tic-monitor: recording", vista)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord(" "):
        break
    if tecla == ord("q"):
        cam.release()
        cv2.destroyAllWindows()
        raise SystemExit("Cancelled: nothing was saved.")
    if tecla == ord("c"):
        for salto in (1, 2):  # next camera that works (up to 3: Mac, iPhone, external)
            otra, f2 = abrir((indice + salto) % 3)
            if otra is not None:
                cam.release()
                cam, frame, indice = otra, f2, (indice + salto) % 3
                break
        continue
    ok, nuevo = cam.read()
    if ok and nuevo is not None:
        frame = nuevo
ok = True
carpeta = Path(__file__).parent / "data" / "sesiones" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
carpeta.mkdir(parents=True)  # only once frames arrive: no empty folders; seconds in the name so nothing gets overwritten
h, w = frame.shape[:2]
fps = cam.get(cv2.CAP_PROP_FPS) or 30
video = cv2.VideoWriter(str(carpeta / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

inicio, n, ajustados = time.monotonic(), 0, 0
with open(carpeta / "frames.csv", "w", newline="") as f:
    tiempos = csv.writer(f)
    tiempos.writerow(["frame", "t"])
    while ok and time.monotonic() - inicio < a.min * 60:
        t = time.monotonic() - inicio
        if frame.shape[:2] != (h, w):  # VideoWriter silently drops frames of another size → resize instead
            frame = cv2.resize(frame, (w, h))
            ajustados += 1
        video.write(frame)
        tiempos.writerow([n, round(t, 3)])
        n += 1
        vista = cv2.flip(frame, 1)
        cv2.putText(vista, f"REC {int(t // 60):02d}:{int(t % 60):02d} / {int(a.min):02d}:00  (q = stop)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if a.guia:  # one type per minute; "NOW" flashes for 1 s every --cada seconds, countdown in between
            tipo = a.guia[int(t // 60) % len(a.guia)].upper()
            falta = a.cada - t % a.cada
            texto, color = (f"NOW: {tipo}", (0, 255, 255)) if falta > a.cada - 1 else (f"{tipo} in {int(falta) + 1}", (255, 255, 255))
            cv2.putText(vista, texto, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
            cv2.putText(vista, texto, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 2)
        cv2.imshow("tic-monitor: recording", vista)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        ok, frame = cam.read()

cam.release()
video.release()
cv2.destroyAllWindows()
dur = time.monotonic() - inicio
escritos = int(cv2.VideoCapture(str(carpeta / "video.mp4")).get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Saved {carpeta.relative_to(Path(__file__).parent)} · {n} frames · {dur / 60:.1f} min · {n / dur:.1f} real fps"
      + (f" · {ajustados} frames resized" if ajustados else ""))
if escritos != n:  # the video and frames.csv must line up, or the marks would end up shifted in time
    print(f"WARNING: the video has {escritos} frames but {n} were recorded. Tell Claude before labelling.")

# Context for the dashboard (Phase 2): what you were doing and how you felt
if n > 30:
    import json
    if a.guia:  # simulated: training only, never evaluation or dashboard
        ctx = {"actividad": "simulated tics", "estado": "", "simulada": True,
               "nota": "SIMULATED (" + ", ".join(a.guia) + "): training only, never evaluation or dashboard"}
    else:
        try:
            actividad = input("What were you doing? (e.g. working, reading, talking): ").strip()
            estado = input("How did you feel? (e.g. relaxed, tired, stressed): ").strip()
        except EOFError:  # if it runs without a keyboard (in the background), it's left empty and you can add it later
            actividad = estado = ""
        ctx = {"actividad": actividad, "estado": estado, "nota": ""}
    (carpeta / "contexto.json").write_text(json.dumps(ctx, ensure_ascii=False))

# Extract the numbers straight away, so each day is just: record → label
if n > 30:
    from extraer import extraer
    extraer(carpeta)
    print(f"Next: .venv/bin/python etiquetar.py {carpeta.relative_to(Path(__file__).parent)}")
