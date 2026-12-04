"""Turns a session's video into numbers: per frame, the 52 MediaPipe blendshapes (how much each part of the face moves)
and the head pose (yaw = turn, pitch = nod, roll = tilt) for neck tics. Result: features.csv in the session folder.

    .venv/bin/python extraer.py data/sesiones/2026-11-23_12-30
    .venv/bin/python extraer.py --puntos data/sesiones/<s1> <s2> ...   # 468 3D points per frame → puntos.npz
"""
import csv
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODELO = Path(__file__).parent / "models" / "face_landmarker.task"


def angulos(m) -> tuple[float, float, float]:
    """Yaw, pitch, roll in degrees from the face's 4x4 rotation matrix."""
    pitch = math.degrees(math.atan2(-m[1][2], m[2][2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, m[0][2]))))
    roll = math.degrees(math.atan2(-m[0][1], m[0][0]))
    return yaw, pitch, roll


def extraer(carpeta: Path) -> Path:
    tiempos = [float(r["t"]) for r in csv.DictReader(open(carpeta / "frames.csv"))]
    opciones = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODELO)), running_mode=vision.RunningMode.VIDEO,
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    video = cv2.VideoCapture(str(carpeta / "video.mp4"))
    salida = carpeta / "features.csv"
    with vision.FaceLandmarker.create_from_options(opciones) as detector, open(salida, "w", newline="") as f:
        escritor, nombres, i, sin_cara = None, None, 0, 0
        while True:
            ok, frame = video.read()
            if not ok or i >= len(tiempos):
                break
            t = tiempos[i]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            r = detector.detect_for_video(img, int(t * 1000))
            if r.face_blendshapes:
                bs = r.face_blendshapes[0]
                if escritor is None:
                    nombres = [b.category_name for b in bs]
                    escritor = csv.writer(f)
                    escritor.writerow(["frame", "t", "cara", "yaw", "pitch", "roll"] + nombres)
                yaw, pitch, roll = angulos(r.facial_transformation_matrixes[0])
                escritor.writerow([i, t, 1, round(yaw, 2), round(pitch, 2), round(roll, 2)] + [round(b.score, 4) for b in bs])
            else:
                sin_cara += 1
                if escritor is not None:
                    escritor.writerow([i, t, 0, "", "", ""] + [""] * len(nombres))
            i += 1
    print(f"{salida} · {i} frames · face found in {100 * (i - sin_cara) / max(i, 1):.0f}%")
    return salida


def extraer_puntos(carpeta: Path) -> Path:
    """The 468 3D face-mesh points per frame (pixels; z on the x scale), for frames with a face → puntos.npz.
    Richer than the 52 blendshapes (it's what the tic-detection papers use). Alignment happens later, in modelo.py."""
    import numpy as np
    tiempos = [float(r["t"]) for r in csv.DictReader(open(carpeta / "frames.csv"))]
    opciones = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODELO)), running_mode=vision.RunningMode.VIDEO, num_faces=1)
    video = cv2.VideoCapture(str(carpeta / "video.mp4"))
    ts, pts = [], []
    with vision.FaceLandmarker.create_from_options(opciones) as detector:
        i = 0
        while True:
            ok, frame = video.read()
            if not ok or i >= len(tiempos):
                break
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            r = detector.detect_for_video(img, int(tiempos[i] * 1000))
            if r.face_landmarks:
                ts.append(tiempos[i])
                pts.append([(l.x * w, l.y * h, l.z * w) for l in r.face_landmarks[0][:468]])
            i += 1
    salida = carpeta / "puntos.npz"
    np.savez_compressed(salida, t=np.array(ts), puntos=np.array(pts, dtype=np.float32))
    print(f"{salida} · {len(ts)}/{i} frames with a face")
    return salida


if __name__ == "__main__":
    if sys.argv[1] == "--puntos":
        for c in sys.argv[2:]:
            extraer_puntos(Path(c))
    else:
        extraer(Path(sys.argv[1]))
