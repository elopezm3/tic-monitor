"""Personal tic model: classifies 1.5-s windows as "tic starts here" / "no tic" from the SHAPE of the movement.

Per window and per signal (face blendshapes + head pose):
  rise     = max − median of the 1 s before (how much it goes up)
  speed    = maximum frame-to-frame change (how sharp it is)
  returns  = |end − start| relative to the rise (a tic RETURNS; turning to talk to someone stays put)
  talk     = jaw activity in the window (speaking vs a mouth tic)

Honest evaluation, leave-one-session-out: train on all sessions except one and measure on that one.
Scored by EPISODE (tics <1.5 s apart = one episode): a detection counts if it falls −0.5 s..+1.5 s from its start.

Two stages: revisar.proponer finds moments of sudden FACE movement and the classifier decides which candidates are
tics (window features centred on the candidate). FACE ONLY since 2026-12-03: neck marks and head pose are left out
(neck may come back as its own stage). Simulated sessions (contexto.json "simulada") are used for TRAINING ONLY;
the score always comes from the real sessions. Compares gradient boosting with a simpler logistic regression,
with and without the simulated tics.

    .venv/bin/python modelo.py            # full comparison
    .venv/bin/python modelo.py --curva    # learning curve: does more data help?
    .venv/bin/python modelo.py --3d       # 3D face points (extraer.py --puntos) vs blendshapes
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

DATOS = Path(__file__).parent / "data" / "sesiones"
SENALES = ["eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "browDownLeft", "browDownRight", "browInnerUp",
           "browOuterUpLeft", "browOuterUpRight", "cheekSquintLeft", "cheekSquintRight", "cheekPuff", "noseSneerLeft",
           "noseSneerRight", "mouthSmileLeft", "mouthSmileRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
           "mouthFunnel", "mouthLeft", "mouthRight", "mouthStretchLeft", "mouthStretchRight", "mouthRollLower",
           "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthUpperUpLeft", "mouthUpperUpRight", "jawOpen",
           "jawLeft", "jawRight", "yaw", "pitch", "roll"]
VENTANA, PASO, PREVIO = 1.5, 0.25, 1.0


def cargar(carpeta: Path):
    filas = [r for r in csv.DictReader(open(carpeta / "features.csv")) if r["cara"] == "1"]
    t = np.array([float(r["t"]) for r in filas])
    X = np.array([[float(r[s]) for s in SENALES] for r in filas])
    marcas = np.array(sorted(float(r["t"]) for r in csv.DictReader(open(carpeta / "etiquetas.csv"))))
    return t, X, marcas


def ventanas(t, X, inicios=None, habla_col=SENALES.index("jawOpen")):
    if inicios is None:
        inicios = np.arange(PREVIO, t[-1] - VENTANA, PASO)
    feats = []
    for a in inicios:
        w = (t >= a) & (t < a + VENTANA)
        b = (t >= a - PREVIO) & (t < a)
        if w.sum() < 5 or b.sum() < 5:
            feats.append(np.zeros(X.shape[1] * 4 + 1))
            continue
        x, base = X[w], np.median(X[b], axis=0)
        sube = x.max(0) - base
        baja = base - x.min(0)
        rango = np.maximum(sube, baja)
        rapidez = np.abs(np.diff(x, axis=0)).max(0)
        vuelve = np.abs(x[-1] - x[0]) / (rango + 1e-3)
        habla = np.std(X[w][:, habla_col]) if habla_col is not None else 0.0
        feats.append(np.concatenate([sube, baja, rapidez, vuelve, [habla]]))
    return inicios, np.array(feats)


def etiquetas_ventana(inicios, marcas):
    # positive if a tic STARTS in the first two thirds of the window (so the window sees its rise and its return)
    return np.array([np.any((marcas >= a) & (marcas < a + VENTANA * 2 / 3)) for a in inicios]).astype(int)


def eventos(inicios, prob, umbral):
    ev, ultimo = [], -9.0
    for a, p in zip(inicios, prob):
        if p >= umbral and a - ultimo > 1.0:
            ev.append(a + VENTANA / 3)
        if p >= umbral:
            ultimo = a
    return np.array(ev)


def medir(ev, marcas):
    usadas, tp = set(), 0
    for e in ev:
        i = next((i for i, m in enumerate(marcas) if i not in usadas and -0.5 <= e - m <= 1.5), None)
        if i is not None:
            usadas.add(i)
            tp += 1
    return tp, len(ev) - tp, len(marcas) - tp


CARA_SENALES = [x for x in SENALES if x not in ("yaw", "pitch", "roll")]


def cerca(ts, marcas):
    """For each instant, is there a mark it would match (detection between −0.5 s and +1.5 s after the mark)?"""
    return np.array([np.any((x - marcas >= -0.5) & (x - marcas <= 1.5)) for x in ts], dtype=bool)


def episodios(marcas, hueco=1.5):
    """Tics come in bursts: marks less than `hueco` s after the previous one join its episode (kept: the first mark)."""
    return marcas[np.diff(marcas, prepend=-np.inf) >= hueco]


# Signals each face tic lives in (mapping 2026-12-03) + left/right pairs to measure symmetry
CLAVE = ["mouthSmileLeft", "mouthSmileRight", "browOuterUpLeft", "browOuterUpRight", "browInnerUp",
         "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft", "browDownRight", "mouthPressLeft"]
PARES = [(0, 1), (2, 3), (5, 6), (7, 8)]


def forma(t, X, ev):
    """SHAPE of the movement around each candidate, per key signal, over its 5-s rolling median:
    peak · duration above half the peak (a tic is brief, a smile lasts) · time to peak · how much is left 1 s after
    the peak (a tic returns) · plus L/R symmetry per pair and jaw activity (talking)."""
    from numpy.lib.stride_tricks import sliding_window_view
    K = X[:, [CARA_SENALES.index(k) for k in CLAVE]]
    D = K - np.median(sliding_window_view(np.pad(K, ((75, 74), (0, 0)), mode="edge"), 150, axis=0), axis=2)
    jaw = X[:, CARA_SENALES.index("jawOpen")]
    feats = []
    for e in ev:
        w = np.where((t >= e - 1.0) & (t < e + 2.0))[0]
        if len(w) < 10:
            feats.append(np.zeros(len(CLAVE) * 4 + len(PARES) + 1))
            continue
        tw, dw = t[w], D[w]
        f = []
        for j in range(len(CLAVE)):
            x = dw[:, j]
            i = int(np.argmax(np.where(tw <= e + 1.0, x, -np.inf)))  # peak near the candidate
            pico = max(x[i], 1e-3)
            arriba = x >= pico / 2
            a = i
            while a > 0 and arriba[a - 1]:
                a -= 1
            b = i
            while b < len(x) - 1 and arriba[b + 1]:
                b += 1
            despues = x[min(np.searchsorted(tw, tw[i] + 1.0), len(x) - 1)]
            f += [pico, tw[b] - tw[a], tw[i] - tw[a], despues / pico]
        picos = dw.max(0)
        f += [min(picos[l], picos[r]) / max(picos[l], picos[r], 1e-3) for l, r in PARES]
        f.append(np.std(jaw[(t >= e - 2) & (t < e + 2)]))
        feats.append(f)
    return np.array(feats)


CACHE_VERSION = "2026-12-03b"  # change it when the features or the proposer change


def preparar(carpeta: Path):
    """Candidates + features + labels of a session. Cached in the session folder (it takes ~1 min per session)."""
    cache = carpeta / "cache_modelo.npz"
    huella = f"{CACHE_VERSION}|{(carpeta / 'etiquetas.csv').stat().st_mtime}|{(carpeta / 'features.csv').stat().st_mtime}"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["huella"]) == huella:
            return z["cand"], {k: z[k] for k in ("windows", "shape", "both")}, z["y"], z["cara"], z["cuello"]
    datos = _preparar(carpeta)
    cand, F, y, cara, cuello = datos
    np.savez(cache, huella=huella, cand=cand, y=y, cara=cara, cuello=cuello, **F)
    return datos


def _preparar(carpeta: Path):
    from revisar import proponer
    t, X, _ = cargar(carpeta)
    filas = list(csv.DictReader(open(carpeta / "etiquetas.csv")))
    cara = episodios(np.array(sorted(float(r["t"]) for r in filas if r["tipo"] != "neck")))
    cuello = np.array(sorted(float(r["t"]) for r in filas if r["tipo"] == "neck"))
    cand = proponer(carpeta, k_cuello=np.inf) - VENTANA / 3  # window start; the event (start + VENTANA/3) is the candidate
    _, F = ventanas(t, X[:, : len(CARA_SENALES)], cand)
    ev = cand + VENTANA / 3
    G = forma(t, X[:, : len(CARA_SENALES)], ev)
    y = cerca(ev, cara).astype(int)
    y[(y == 0) & cerca(ev, cuello)] = -1  # near a neck tic: neither tic nor "not tic" → ignored
    return cand, {"windows": F, "shape": G, "both": np.hstack([F, G])}, y, cara, cuello


def loso(reales, simuladas, crear, umbrales, con_sim, rasgos="shape"):
    for umbral in umbrales:
        tp = fp = fn = 0
        for prueba in reales:
            entreno = [reales[k] for k in reales if k != prueba] + (list(simuladas.values()) if con_sim else [])
            Xtr = np.vstack([d[1][rasgos] for d in entreno])
            ytr = np.concatenate([d[2] for d in entreno])
            Xtr, ytr = Xtr[ytr >= 0], ytr[ytr >= 0]
            peso = np.where(ytr == 1, (ytr == 0).sum() / max(ytr.sum(), 1), 1.0)
            m = crear()
            m.fit(Xtr, ytr, **({"clf__sample_weight": peso} if hasattr(m, "steps") else {"sample_weight": peso}))
            cand, F, y, cara, cuello = reales[prueba]
            ev = eventos(cand, m.predict_proba(F[rasgos])[:, 1], umbral)
            ev = ev[~cerca(ev, cuello) | cerca(ev, cara)]  # firing on a neck tic is neither a hit nor a false alarm
            a, b, c = medir(ev, cara)
            tp, fp, fn = tp + a, fp + b, fn + c
        print(f"    threshold {umbral}: found {tp}/{tp + fn} (recall {tp / max(tp + fn, 1):.2f}) · "
              f"precision {tp / max(tp + fp, 1):.2f} · false alarms {fp}")


def alinear(P, ref):
    """Similarity Procrustes per frame: removes head position, size and rotation; what's left is the expression."""
    A = P - P.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=(1, 2), keepdims=True)
    R0 = ref - ref.mean(0)
    R0 /= np.linalg.norm(R0)
    U, _, Vt = np.linalg.svd(np.einsum("nki,kj->nij", A, R0))
    d = np.sign(np.linalg.det(U @ Vt))  # no reflections
    U[:, :, -1] *= d[:, None]
    return A @ (U @ Vt)


def movimiento_3d(carpeta: Path):
    """Aligned 3D points minus their 5-s moving average (removes the resting face and slow drift). → t, (n, 1404)."""
    z = np.load(carpeta / "puntos.npz")
    t, P = z["t"], z["puntos"].astype(np.float64)
    ref = P[len(P) // 2]
    for _ in range(2):
        A = alinear(P, ref)
        ref = A.mean(0)
    V = A.reshape(len(A), -1)
    c = np.cumsum(np.pad(V, ((76, 75), (0, 0)), mode="edge"), axis=0)
    media = (c[150:] - c[:-150]) / 150
    return t, V - media[: len(V)]


def rasgos_3d(reales, simuladas, componentes=20):
    """Adds "3d" (window features over the top PCA components of the 3D movement) and "bs+3d" to each session.
    PCA is fitted on all sessions without labels (unsupervised)."""
    from sklearn.decomposition import PCA
    todas = {**reales, **simuladas}
    mov = {s: movimiento_3d(DATOS / s) for s in todas}
    pca = PCA(componentes, random_state=0).fit(np.vstack([d[1][::10] for d in mov.values()]))
    print(f"3D: PCA of {mov[next(iter(mov))][1].shape[1]} coordinates → {componentes} components "
          f"({pca.explained_variance_ratio_.sum():.0%} of the movement)")
    for s, d in todas.items():
        t, D = mov[s]
        _, G = ventanas(t, pca.transform(D), d[0], habla_col=None)
        d[1]["3d"] = G
        d[1]["bs+3d"] = np.hstack([d[1]["windows"], G])


def curva(reales, crear, rasgos="windows", repeticiones=5, semilla=0, ks=None):
    """Learning curve: for each test session, train on k random OTHER real sessions (k = 1..n-1, several draws).
    Threshold-free metrics at candidate level, pooled: ROC AUC and average precision (AP; chance = share of tics)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(semilla)
    nombres = list(reales)
    for k in ks or range(1, len(nombres)):
        aucs, aps = [], []
        for _ in range(repeticiones):
            ys, ps = [], []
            for prueba in nombres:
                otras = [x for x in nombres if x != prueba]
                elegidas = rng.choice(otras, size=k, replace=False)
                Xtr = np.vstack([reales[x][1][rasgos] for x in elegidas])
                ytr = np.concatenate([reales[x][2] for x in elegidas])
                Xtr, ytr = Xtr[ytr >= 0], ytr[ytr >= 0]
                if ytr.sum() == 0:
                    continue
                peso = np.where(ytr == 1, (ytr == 0).sum() / ytr.sum(), 1.0)
                m = crear()
                m.fit(Xtr, ytr, **({"clf__sample_weight": peso} if hasattr(m, "steps") else {"sample_weight": peso}))
                F, y = reales[prueba][1][rasgos], reales[prueba][2]
                ys.append(y[y >= 0])
                ps.append(m.predict_proba(F[y >= 0])[:, 1])
            y, pr = np.concatenate(ys), np.concatenate(ps)
            aucs.append(roc_auc_score(y, pr))
            aps.append(average_precision_score(y, pr))
        print(f"    trained on {k} session(s): AUC {np.mean(aucs):.2f} ± {np.std(aucs):.2f} · AP {np.mean(aps):.3f} ± {np.std(aps):.3f}")


if __name__ == "__main__":
    import json
    import sys
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    simulada = lambda p: (p / "contexto.json").exists() and json.loads((p / "contexto.json").read_text()).get("simulada")
    sesiones = sorted(p for p in DATOS.iterdir() if (p / "etiquetas.csv").exists() and (p / "features.csv").exists())
    reales = {s.name: preparar(s) for s in sesiones if not simulada(s)}
    simuladas = {s.name: preparar(s) for s in sesiones if simulada(s)}
    n = sum(len(d[3]) for d in reales.values())
    cubiertas = sum(medir(d[0] + VENTANA / 3, d[3])[0] for d in reales.values())
    print(f"{len(reales)} real sessions · {n} face-tic EPISODES (tics <1.5 s apart = one episode; neck left out)"
          f" · proposer catches {cubiertas}/{n}")
    print(f"{len(simuladas)} simulated sessions · {sum(len(d[3]) for d in simuladas.values())} simulated tics (training only)\n")
    modelos = {
        "gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0),
        "logistic regression": lambda: Pipeline([("esc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=2000))]),
    }
    if "--3d" in sys.argv:
        rasgos_3d(reales, simuladas)
        tasa = np.mean(np.concatenate([d[2][d[2] >= 0] for d in reales.values()]))
        print(f"Trained on the other 6 real sessions, tested on each (AP by chance = {tasa:.3f})")
        for rasgos in ("windows", "3d", "bs+3d"):
            for nombre, crear in modelos.items():
                print(f"  [{rasgos}] {nombre}:")
                curva(reales, crear, rasgos, repeticiones=1, ks=[len(reales) - 1])
        sys.exit()
    if "--curva" in sys.argv:
        tasa = np.mean(np.concatenate([d[2][d[2] >= 0] for d in reales.values()]))
        print(f"Learning curve (AP by chance = {tasa:.3f})")
        for nombre, crear in modelos.items():
            print(f"  {nombre} [windows features]:")
            curva(reales, crear)
        sys.exit()
    for rasgos in ("windows", "shape", "both"):
        for nombre, crear in modelos.items():
            for con_sim in (False, True):
                print(f"  [{rasgos} features] {nombre}, {'WITH' if con_sim else 'without'} simulated:")
                loso(reales, simuladas, crear, (0.3, 0.5, 0.7), con_sim, rasgos)
