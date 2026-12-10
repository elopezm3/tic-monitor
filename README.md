# tic-monitor

I've had facial and neck tics all my life. This is a personal app to measure them with the Mac's camera, see how they change over time, and understand what triggers them. Inspired by CBIT (Comprehensive Behavioral Intervention for Tics), the first-line behavioural therapy.

**It does not replace a professional.** The goal is to give objective data to me and to a therapist.

## Principles
- **Measure without interrupting.** Real-time alerts are **off by default**: paying attention to tics can increase them (Frontiers in Psychiatry, 2020). They're only switched on if my own data shows they help.
- **Private by design.** Everything runs on this Mac. In daily use no video is stored, only numbers. `data/` never goes to git.
- **Validated against my own counts.** Every detector is compared against tics I marked by hand (golden set), just like in my candidate-search project.

## Phase 1: measure (current)
1. `python3.12 -m venv .venv && .venv/bin/pip install mediapipe opencv-python`
2. Record a session (5–10 min working normally): `.venv/bin/python grabar.py --min 5`
3. Mark the tics by hand: `.venv/bin/python etiquetar.py data/sesiones/<session>`
4. Extract the numbers (blendshapes + head pose): `.venv/bin/python extraer.py data/sesiones/<session>`
5. Personal model with leave-one-session-out evaluation: `.venv/bin/python modelo.py`
6. Assisted labelling (the machine proposes, you confirm): `.venv/bin/python revisar.py data/sesiones/<session>`

## Status (Dec 2026)
- Manual counts and the evolution dashboard (`dashboard.py`) work, and show my tic rate going down.
- The automatic detector is not there yet: the best model finds about 40% of tic episodes, with too many false alarms. Every experiment and number is in `DECISIONS.md`; the story is in `JOURNEY.md`.

## Next phases
- **Phase 2, understand:** evolution dashboard + context (sleep, stress, caffeine, meetings), i.e. CBIT's functional analysis.
- **Phase 3, practise:** optional awareness-training sessions and competing response, ideally with a therapist.
