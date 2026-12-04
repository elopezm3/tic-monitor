# Decisions and findings

## 2026-11-23: Phase 1 setup
- **Detection with MediaPipe Face Landmarker** (52 blendshapes + head pose from the transformation matrix), all local on the M1.
  Extraction is faster than real time: 5 min of video in 2:14, so live detection is possible.
- **Alerts off by default:** attention to tics can increase them (Frontiers in Psychiatry 2020). They only get switched on if my data shows they help.
- **Privacy:** `data/` (videos, marks, numbers) is in `.gitignore` and never leaves the Mac.
- **Camera:** with the iPhone nearby, Continuity Camera becomes camera 0 → use `--cam 1` for the Mac's camera. Always use the same camera so sessions are comparable.
- **Tic types for labelling:** eyes, mouth, cheeks, nose, brows, neck, other. Cheeks and nose were added after watching my own video.

## 2026-11-23: Session 1 (5 min, 20 tics marked by hand = 4.0/min)
- Types: cheeks 8 · neck 6 · brows 3 · nose 3. Per minute: 8, 3, 3, 4, 2 (the first minute is higher, possibly from being aware of the camera).
- **How visible each type is** (separability = chance a window with a tic peaks higher than a random tic-free window; 1.0 perfect, 0.5 chance).
  Signal = deviation from a 5-s rolling median in robust units (MAD); for neck, head angular speed.

| type | separability | note |
|---|---|---|
| cheeks | 0.99 | peak ~120× the normal variation |
| brows | 0.97 | |
| neck | 0.84 | overlaps with normal head movements (looking at the keyboard, shifting) |
| nose | 0.00 → **1.00** | `noseSneer*` stays at 0; my nose tic shows up as **`browDown*`** (the frown pulls the brows down) |

- **Lesson:** a blendshape's name doesn't guarantee it captures my tic → map each type with my own data.
- **Limit:** one session and few examples (nose and brows n=3). Thresholds can't be fitted and measured on the same session → record 2–3 more and evaluate on sessions not seen (leave-one-session-out).

## 2026-11-24: Session 2 and the first threshold detector (it doesn't work yet)
- Session 2 (2026-11-23_16-52, 5 min, face found in 98%): **4 marks, all in the first 2.5 min** (84, 84, 87, 145 s) → labelling probably incomplete; confirm with the user.
- Session 2 has **much more head movement**: yaw ±25–40° every minute (session 1: −13..3°).
- **Threshold detector** (rise over a 5-s rolling median per group: cheeks / upper face [brows+nose] / neck = head angular speed), thresholds chosen on session 1 only:
  - v1 dividing by MAD: session 1 found 6/20 · session 2 found 0/4 with **63 false alarms**. Cause: MAD ~0 when the face is still → the signal explodes.
  - v2 without division: session 1 found **9/20** (1.6 false alarms/min) · session 2 found **1/4** with **112 false alarms** (22/min).
- **Lesson:** *visible* (separability 0.84–0.99 in session 1) ≠ *detectable with a threshold*. A detector has to tell a tic (brief, sharp, **returns**) from normal movement (slower, sustained: turning to look at something), and has to normalise for head pose.
- **Next:** complete session 2's labels, record 1–2 more sessions, and move to a personal model on time windows (as in the Bar-Ilan study), evaluated on unseen sessions.
- **Confirmed (user, 2026-11-24): session 2's labels are complete.** There were no more tics after 2:25. Context: at the computer **while talking with his wife** → the head turns (yaw ±25–40°) and mouth/cheek/brow movements come from talking and expressing, not from tics. The 112 false alarms are real false alarms → session 2 is valuable data of **"conversation without tics"**, so the model learns to ignore speech and gestures.
- **Observation for Phase 2 (not a conclusion, n=2):** 4.0 tics/min working alone vs **0.8 tics/min talking with someone**. Consistent with the literature (attention on a task or person lowers tics), but it needs many sessions to confirm.
- **Risk to handle:** with `num_faces=1`, if another person enters the frame MediaPipe could follow their face. Detect it (e.g. `num_faces=2` and keep the largest or most centred face), and privacy: other people should know about it or stay out of frame.

## 2026-11-24: Session 3 and the first personal model (`modelo.py`)
- Session 3 (2026-11-24_11-54, 5 min, face found in 100%): **33 tics = 6.6/min**, a new dominant type: **mouth 27** (+ nose 3, neck 1, brows 1, cheeks 1). Total: 3 sessions, **57 tics**.
- Bug fixed: folders were named by minute → a recording started in the same minute **overwrote** the previous one (only a 9-s aborted attempt was lost). Now with seconds, and `mkdir` without `exist_ok`.
- **Model:** HistGradientBoosting over 1.5-s windows (step 0.25 s) with the movement's shape per signal (rise, drop, speed, "returns", jaw activity as a speech proxy); positive class balanced with weights.
- **Leave-one-session-out:** recall **0.02** (1/57). Main cause: **each session has different tic types** (mouth almost only in session 3; neck almost only in session 1), so the model never saw the type it's tested on.
- **Diagnostic, temporal split** (1st half of each session → 2nd half): recall **0.16–0.20**, precision **0.45–1.00**, false alarms ≤1.2/min (0 with threshold 0.85).
  The approach holds up when it detects (high precision), but finds few.
- **Causes and next steps:**
  1. too little data per type (~28 tics to train across 6 types) → aim for **8–10 sessions** with variety;
  2. possible delay in the marks (human reaction time) → measure the offset between the mark and the signal's peak, and correct it;
  3. later, a "talking" vs "not talking" context and models per tic type.
- **Session 3 context (user):** reading. 6.6 tics/min, the highest so far (vs 0.8 talking with someone). Phase 2 hypothesis: passive activities with the attention free → more tics.
- **Offset between the hand mark and the movement** (moment of fastest change, per type): overall median **−0.10 s** → the marks are precise, so no correction is needed. Mouth is more variable (median −0.36 s, IQR −0.63..+0.23): while reading the mouth moves a little (subvocalising), so the onset is ambiguous. The main bottleneck is the amount of data, not the quality of the marks.

## 2026-11-24: The "mouth" marks are dropped (user's decision)
- The user decided the **27 mouth marks** in session 3 (reading) **were not tics**: mouth movements while reading (subvocalising). Clues that pointed to it: they only appeared while reading, and the onset was diffuse (mark–movement offset much more variable).
- Removed from `etiquetas.csv`; backup in `etiquetas_con_boca.csv` (same session).
- **Session 3 corrected: 6 tics = 1.2/min** (nose 3, neck 1, brows 1, cheeks 1). **The "reading → more tics" hypothesis is withdrawn**: it was an artefact of the labelling.
- Now: session 1 = 4.0/min (working alone) · session 2 = 0.8/min (talking) · session 3 = 1.2/min (reading). Total **30 tics**.
- Lesson: before drawing conclusions about context, confirm the labels are what we think (just like the anonymised data in the candidate project).

## 2026-11-24: Session 4 (15 min) and frames dropped by VideoWriter
- Session 4 (2026-11-24_13-04-26, 15 min, face found in 98%): `frames.csv` had **26,749** frames but the video only **21,016**. OpenCV's VideoWriter **silently drops** frames it doesn't accept (probably a camera reconfiguration mid-recording).
  Effect: the timestamps were compressed (the numbers said 11.8 min instead of 15).
- **Repair:** `frames.csv` rewritten by spreading the 21,016 frames evenly over the real 15 min (23.4 effective fps); the original is in `frames_original.csv`. **Limit:** we don't know where the losses happened, so absolute times can be off locally. Marks and features stay aligned with each other (both use the frame index).
- **Prevention in `grabar.py`:** frames of another size are resized before writing (and counted), and at the end it checks that the video has the same number of frames as `frames.csv`, warning if not.
- New **preview** before recording (c = change camera, space = record): the number of the Mac's camera changes with Continuity Camera.

## 2026-11-24: Assisted labelling (`revisar.py`)
- The proposer shows **peaks** of movement (rise of any face signal over its 5-s median, or head speed), ≥1 s apart; mouth/jaw are left out (reading/talking).
  The first version grouped "active stretches" and **got worse with more sensitivity** (with a low threshold the signal stays on and it only proposed the start). Fixed with peak picking.
- **Calibration** against the 30 hand-marked tics (sessions 1–3), tolerance ±1 s:

| sensitivity (face / neck °/s) | catches | moments/min |
|---|---|---|
| 0.05 / 20 | 97% | 36 |
| **0.08 / 30 (default)** | **90%** | **29** |
| 0.12 / 40 | 83% | 23 |
| 0.25 / 80 | 60% | 13 |

- **Today the saving is small:** ~430 moments for 15 min ≈ 10–15 min of review vs 15 min labelling by hand at 1x. The gain arrives when the model learns from the "not a tic" answers (`revisados.csv`) and proposes fewer false moments.
- **Risk:** 10% of tics are never shown. Rule: label a session by hand from time to time to measure what the proposer misses.
- User's decision: session 4 is labelled by hand at 1x; assisted mode for later.

## 2026-11-29: Session 4 labelled and a two-stage model
- Session 4 labelled by hand at 1x: **17 tics = 1.1/min** (neck 10, mouth 3, brows 3, cheeks 1). Total: 4 sessions, **47 tics**; neck is now the most frequent (17).
- `modelo.py` (windows every 0.25 s) with 4 sessions, leave-one-session-out: recall **0.04** (2/47), precision 0.67. Too conservative: ~1 positive window in 100.
- **Two stages** (proposer `revisar.proponer` → classifier over its candidates, same window features):
  - the proposer catches **40/47** (85%);
  - leave-one-session-out: threshold 0.2 → recall **0.21** (10/47), precision 0.27, 27 false alarms; threshold 0.5 → recall 0.09, precision 0.33.
  - Better than windows, but not usable yet: 39 tics vs ~800 "not tic" candidates.
- **Conclusion:** the bottleneck is still the amount of data (dozens of tics; similar studies use hundreds). Neck is the hardest to separate from normal head turns.
- **Next:** keep accumulating sessions; then consider models per type (neck vs face) and assisted review once the classifier ranks well enough to cut the candidates down.

## 2026-11-29: Phase 2 starts: evolution dashboard (`dashboard.py`)
- Generates `data/dashboard.html` (private, no external dependencies) from the hand marks + `contexto.json` per session (activity, state, note).
- Contents: KPIs (sessions, minutes, average rate, last session), tics/min per session (a single series → no legend; hover with context), bars stacked by type (fixed type → color slot order, from the dataviz skill's validated categorical palette; legend + table view as relief for the low-contrast slots), and a table with all the detail.
- Light/dark mode via CSS tokens. Checked visually (fix: the extreme x-axis labels were getting cut off).
- The user's decision: keep accumulating sessions (manual labelling) before improving the model.

## 2026-12-01: Sessions 5 and 6
- Session 5 (2026-11-29_11-58-39, 4.6 min, working, feeling normal): **3 tics = 0.7/min** (all neck).
- Session 6 (2026-11-30_17-50-26, 10 min, working, feeling normal, face found in 99%, no dropped frames): **35 tics = 3.5/min** (neck 13, brows 10, cheeks 6, nose 6).
- Total: 6 sessions, ~45 min, **85 tics** (~1.9/min). Neck is still the most frequent (33).
- **Observation (not a conclusion, n=4):** the "working" sessions go from 0.7 to 4.0/min and line up with the time of day (from the folder name): 11:58 → 0.7 · 13:04 → 1.1 · 14:39 → 4.0 · 17:50 → 3.5. Hypothesis for Phase 2: **more tics in the afternoon** (tiredness?). To tell it apart from other causes, record in the morning and in the afternoon on the same day, and note how long you had been working.
- The context question at the end of `grabar.py` is still empty when the recording runs in the background → the context is collected in chat.

## 2026-12-03: Session 7, and the afternoon hypothesis weakens
- Session 7 (2026-12-01_13-46-13, 10 min, started 13:46, face found in 100%): working + looking at the phone, **6 hours into the workday**. **9 tics = 0.9/min** (cheeks 3, brows 2, neck 2, nose 2).
- Total: 7 sessions, ~55 min, **94 tics**.
- **The "more tics in the afternoon / when tired" hypothesis doesn't hold up here:** 6 hours of work and early afternoon, yet one of the lowest rates. Working sessions by start time: 11:58 → 0.7 · 13:04 → 1.1 · **13:46 → 0.9** · 14:39 → 4.0 · 17:50 → 3.5.
- Possible alternative (n=1): attention on the phone acts like talking with someone (0.8) → engaged attention, fewer tics. Still too few sessions to separate time of day, tiredness and type of attention.

## 2026-12-03: Retraining with 7 sessions (94 tics): no real improvement
- The two-stage evaluation now lives in `modelo.py` (it was a one-off script before, so it couldn't be reproduced). One run takes ~9 min on the M1.
- **Windows every 0.25 s**, leave-one-session-out: threshold 0.5 → **11/94 (recall 0.12)**, precision 0.14, 70 false alarms. With 4 sessions it was 2/47 (0.04): it finds more, but with many false alarms.
- **Two stages:** the proposer catches **73/94 (78%)**, down from 85% with 4 sessions. Threshold 0.2 → **7/94 (0.07)**, precision 0.25; threshold 0.5 → 5/94, precision 0.45, 6 false alarms. Worse than the 0.21 recall measured with 4 sessions (caveat: that number came from the one-off script, and the alignment may not be identical).
- **Reading:** doubling the data didn't change the picture. The model is precise when it fires but almost never fires. Sessions vary a lot (0.7–4.0/min; phone, talking), and 94 tics spread over 5 types and 145 features is still very little for gradient boosting.
- **Options for next time:** (a) a simpler model with fewer features (e.g. logistic regression on the few signals that mapped each type in session 1, with separability 0.97–1.0); (b) separate models for face and neck; (c) keep accumulating. The dashboard (hand counts) remains the reliable measurement for now.

## 2026-12-03: Neck out of scope for now; the lower rates are real improvement
- **The user decided to remove neck tics from the model for now**, and maybe add them back in a later stage (e.g. its own model on head angles). Reasons: neck is the hardest type to separate from normal head movements (separability 0.84 vs 0.97–1.0 for face types), it uses different signals (head pose vs blendshapes), and it's the main source of false alarms. The neck marks stay in `etiquetas.csv` and still count in the dashboard; the model will focus on face tics.
- **Clarification (user):** the quieter recent sessions are not deliberate suppression during recording. The user is **actually getting better**: fewer tics in daily life. So the rates are real measurements, and the time-of-day/phone observations of session 7 still stand as observations.
- **Next:** record sessions of **simulated** face tics (the user knows how each one looks) to add training examples. Rule: simulated sessions are used **for training only, never for evaluation or the dashboard**.

## 2026-12-03: Simulated tics (guide mode) and the face-only model
- `grabar.py --guia cheeks brows nose` (guide mode): one type per minute, `NOW: <TYPE>` every 6 s (`--cada`); the session is saved with `"simulada": true` and skipped by the dashboard. Two simulated sessions: 2026-12-03_12-02-15 (12 cheeks, 4 brows; the user left the frame at 1:22) and 2026-12-03_12-12-33 (12 brows, 9 nose) → **37 simulated tics**.
- `modelo.py` is now **face only** (neck marks ignored: neither hit nor false alarm; no head pose), two stages, simulated sessions **in training only**, score on the 7 real sessions (59 face tics). The proposer (face part) catches 44/59 (75%).

| model | simulated | threshold | found | precision | false alarms |
|---|---|---|---|---|---|
| gradient boosting | no | 0.5 | 2/59 | 0.29 | 5 |
| gradient boosting | yes | 0.5 | 1/59 | 0.05 | 21 |
| logistic regression | no | 0.5 | 22/59 (0.37) | 0.10 | 192 |
| logistic regression | yes | 0.5 | 21/59 (0.36) | 0.06 | 316 |

- **The simulated tics didn't help; they added false alarms.** Likely reason: simulated brows are **~2× bigger** than real ones (median rise 0.25 vs 0.14); nose is similar (0.27 vs 0.26). The model learns "big movement = tic" and then fires on normal expressions.
- **Logistic regression** finds far more (37% vs 3%) but at ~3.5 false alarms/min for ~1 real tic/min: not usable as a counter, though it could serve as a more selective proposer for assisted review.
- **Finding:** `cheekSquint` barely rises at real or simulated cheek marks (median 0.00) → the cheek tic must show up in another signal; map it like nose was mapped (nose → browDown).

## 2026-12-03: Mapping each face tic type to its signals (all sessions)
- Separability (AUC: chance a window with a tic peaks higher over its 5-s rolling median than a random tic-free window), all 52 blendshapes, real sessions:

| type | n real | best signals (AUC) | simulated (n) |
|---|---|---|---|
| cheeks | 20 | **mouthSmile L/R 0.88**, mouthPressLeft 0.80, mouthDimple 0.75–0.77 | mouthSmile 1.00 (12) |
| brows | 21 | **browOuterUpRight 0.89**, browOuterUpLeft 0.83, browInnerUp 0.83 | browOuterUpRight 1.00 (16) |
| nose | 15 | **mouthSmile L/R 0.83**, mouthUpperUpRight 0.81, browDownLeft 0.75 | mouthStretchRight 0.93 (9) |

- **Corrections to session 1 (n=3 per type):** the cheek tic is not `cheekSquint` but the corners of the mouth pulling up (`mouthSmile`); the brow tic is a **raise** (`browOuterUp`), not a frown; nose shows up more in the upper lip / smile (`mouthUpperUp`, `mouthSmile`) than in `browDown` (0.75 now vs 1.00 with 3 examples).
- **Problem:** cheeks and nose live in **mouth** signals, which the proposer leaves out (to ignore reading and talking). Adding mouthSmile + mouthUpperUp to the proposer did **not** change coverage (43/59 vs 44/59, ~30 candidates/min): the missed tics are not explained by that alone.
- Simulated tics separate perfectly (AUC ~1.00): one more sign they are exaggerated compared to the real ones.
- Real separability of 0.83–0.89 per single signal is decent but not enough on its own: ~1 in 8 tic-free moments peaks as high as a typical tic (normal smiles, raised brows while talking).

## 2026-12-03: The proposer's "misses" were mostly a counting artefact: your tics come in bursts
- Of the 15 face tics counted as missed, only **3** have no candidate near them. The other 12 are tics **less than 1.5 s after another one**: 24 of the 59 real face tics come in quick succession (gaps 0.0–0.97 s; 0.0 = two types marked at the same moment, e.g. cheeks + nose together). Session 6 alone has 12 such pairs.
- The proposer keeps candidates ≥1 s apart and the scoring matches one candidate to one mark → a burst gets one candidate and the rest count as "missed". **Real coverage: 56/59 (95%).**
- The 3 real misses: nose at 27.9 s (session 3) with almost no movement (peak 0.019); mouth at 484.3 s and cheeks at 663.1 s (session 4) with a candidate 0.6 s and 1.0 s **before** the mark (just outside the −0.5 s tolerance).
- **The same artefact lowers the model's recall:** `eventos()` also keeps detections ≥1 s apart. The numbers so far are pessimistic.
- **Proposal:** score by **episode** (marks <1.5 s apart = one episode, as in the tic literature's "bouts"); the dashboard can keep counting individual tics.

## 2026-12-03: Re-scored by episode: same picture
- 59 real face tics → **35 episodes**; the proposer catches **33/35 (94%)**.
- Leave-one-session-out, threshold 0.5: gradient boosting **0/35** (1/35 with simulated); logistic regression **14/35 (0.40)**, precision 0.07, 186 false alarms (~3.4/min) (with simulated: 13/35, 308 false alarms).
- **Conclusion:** the bursts explained the proposer's "misses", but not the classifier's weakness. The bottleneck is telling tic episodes apart from normal expressions (smiling, raising the brows) with ~35 real examples. Simulated tics still don't help.

## 2026-12-03: Outreach to researchers + movement-shape features (in progress)
- **No public pretrained tic model exists** (patient-privacy restrictions on the datasets). The user decided to write to the groups behind the key papers: Lübeck (Brügge, DFKI: nele.bruegge@dfki.de; Münchau, ISMS: alexander.muenchau@uni-luebeck.de) and Bar-Ilan (Bar-Gad: izhar.bar-gad@biu.ac.il). The drafts offer anonymised numeric data, never video; the user decides whether to keep that offer and sends them.
- **Improvement 1, movement-shape features** (`forma()` in `modelo.py`): for 10 key signals from the mapping (mouthSmile, browOuterUp, browInnerUp, mouthUpperUp, browDown, mouthPressLeft), over the 5-s rolling median: peak · duration above half the peak · time to peak · what's left 1 s after the peak; plus L/R symmetry per pair and jaw activity. Hypothesis: a tic is brief and returns, a smile lasts. Compared against the old window features and both combined.
- The story of the project, for publishing it, lives in `JOURNEY.md`.

## 2026-12-03: Result of improvement 1 (movement-shape features): it didn't help
- Leave-one-session-out, 35 real episodes, threshold 0.5:

| features | model | simulated | found | precision | false alarms |
|---|---|---|---|---|---|
| windows (before) | logistic | no | 14/35 (0.40) | 0.07 | 186 |
| **shape** | logistic | no | 9/35 (0.26) | 0.02 | 415 |
| shape | logistic | yes | 18/35 (0.51) | 0.03 | 508 |
| both | logistic | no | 9/35 (0.26) | 0.05 | 165 |
| both | gradient boosting | yes | 3/35 (0.09) | 0.27 | 8 |

- **The hypothesis "a tic is brief, a smile lasts" doesn't separate them here.** The candidates are already brief peaks of movement (that's what the proposer picks), so tics and non-tics have similar durations (e.g. a spot check on one session: median duration ~0.1–0.2 s for both).
- Higher recall with simulated tics (0.51) only comes with more false alarms (~9/min): not a real gain.
- **Conclusion so far:** with blendshapes + ~35 episodes, neither model, nor features, nor simulated data breaks through. The levers left are **more real data** and **richer input** (the 478 3D landmarks, as the literature uses), or the researchers' pretrained network.
- The windows features remain the default (best balance).

## 2026-12-03: Learning curve: more data helps, but slowly
- `modelo.py` now caches each session's candidates/features/labels in `data/sesiones/<s>/cache_modelo.npz` (fingerprint: `CACHE_VERSION` + mtimes of `etiquetas.csv` and `features.csv`). Preparing a session went from ~1 min to ~1 s.
- `modelo.py --curva`: for each real test session, train on k random OTHER real sessions (5 draws), threshold-free metrics at candidate level (ROC AUC; average precision, AP, where chance = 0.026).

| sessions to train | GB AUC | GB AP | LR AUC | LR AP |
|---|---|---|---|---|
| 1 | 0.56 | 0.040 | 0.57 | 0.042 |
| 3 | 0.62 | 0.060 | 0.57 | 0.039 |
| 5 | 0.60 | 0.071 | 0.61 | 0.056 |
| 6 | **0.64** | **0.085** | 0.62 | 0.061 |

- **Reading:** the curve **rises** (gradient boosting AP doubles from 1 to 6 sessions; ~3× chance), so it isn't flat: more data helps. But slowly, and with AUC ~0.6 the ranking among candidates is still weak. It can't be extrapolated reliably from 6 points.
- **Why per-signal AUC was 0.83–0.89 but here it's ~0.6:** there the comparison was tic vs a *random* moment; here it's tic vs other *sudden movements* (the proposer's candidates), which is the hard part.
- **Decision:** both levers. Keep labelling sessions (plus cheap "not a tic" confirmations), and test richer input (3D landmarks) now that experiments are fast.

## 2026-12-04: 3D face points (468-point mesh): no clear gain
- `extraer.py --puntos` saves the 468 3D mesh points per frame (`puntos.npz`, ~90 MB per 10 min, in `data/`). Extraction for all 9 sessions: ~20 min in 3 parallel jobs.
- `modelo.py --3d`: per-frame similarity Procrustes (removes head position, size and rotation; tested on synthetic rotated, scaled and shifted copies: error ~1e-16) → minus the 5-s moving average → PCA without labels over all sessions → the same window features over the components. Same candidates as before; only the classifier input changes.
- Trained on the other 6 real sessions, tested on each (candidate level; AP by chance 0.026):

| input | GB AUC | GB AP | LR AUC | LR AP |
|---|---|---|---|---|
| blendshapes (before) | 0.64 | 0.085 | 0.62 | 0.061 |
| 3D, 20 components (89% of the movement) | 0.57 | 0.043 | 0.54 | 0.037 |
| 3D, 50 components (97%) | 0.61 | 0.057 | – | – |
| blendshapes + 3D (20) | **0.67** | **0.087** | 0.65 | 0.065 |
| blendshapes + 3D (50) | 0.64 | 0.081 | – | – |

- **Reading:** 3D on its own is worse than the blendshapes. Combined there is a small gain (0.64 → 0.67), which is probably within the noise with 35 episodes. The blendshapes were not hiding the answer: whether summarised or raw, my facial tics look like my normal expressions to these models.
- **Conclusion of the model work so far (Nov 23 – Dec 4):** inputs (blendshapes, shape, 3D), models (GB, LR), simulated data and episode scoring have all been tried. The only lever with evidence of progress is **more real labelled data** (learning curve). The manual counts + dashboard are the reliable measurement in the meantime.
