# The journey: building a tic monitor for myself

Material for telling the story (e.g. on LinkedIn). The technical detail and every number live in `DECISIONS.md`. This file is the story: what I tried, what surprised me, what I learned.

## Why
I've had facial and neck tics all my life. I wanted objective data about them, to see how they change, what triggers them, and whether I'm improving. I was inspired by CBIT (Comprehensive Behavioral Intervention for Tics), the first-line behavioural therapy. Two rules from day one:
- **Private by design.** Everything runs on my Mac, and no video ever leaves it.
- **Measure without interrupting.** No real-time alerts by default, because paying attention to tics can increase them.

## The timeline (Nov 23 – Dec 3, 2026)

**Day 1: from webcam to numbers.** MediaPipe Face Landmarker turns each video frame into 52 "blendshapes" (how much each part of the face moves) plus head angles. I built a recorder and a labelling tool with keyboard shortcuts, recorded 5 minutes, and marked 20 tics by hand.

**First surprise: a signal's name means nothing.** My nose tic didn't show up in `noseSneer` at all. Lesson: map each tic with your own data, not with the labels' names.

**First detector: it didn't work.** A threshold detector found 9/20 tics in the session it was tuned on, and gave 112 false alarms on the next one, where I was talking with my wife. Lesson: *visible* is not the same as *detectable*. Talking, smiling and turning the head look like tics to a simple rule.

**The labelling turned out to be wrong.** In a reading session I marked 27 "mouth tics". Looking at the data together, they were movements from reading (subvocalising), not tics. I removed them, and the hypothesis that reading caused more tics disappeared with them. Lesson: check the labels before drawing conclusions.

**Engineering bugs along the way.**
- Two recordings in the same minute overwrote each other.
- OpenCV silently dropped 21% of the frames in a 15-minute session, which squashed the timestamps. I rescued it and added checks.
- The iPhone kept hijacking the camera through Continuity Camera, so I added a camera preview before recording.

**Assisted labelling.** A "jumpy" proposer that flags every sudden movement for me to confirm: it catches about 90% of tics. Today it saves little time, but it laid the groundwork.

**A dashboard (Phase 2).** It shows tics per minute per session, with context (activity, mood). The data started telling a story:
- 4.0/min working alone, 0.8/min talking with someone.
- An "afternoon hypothesis" appeared with 4 sessions, then was weakened by the 7th.

**The best news: I'm getting better.** My recent sessions have far fewer tics, and it isn't because I'm holding them back for the camera. My daily life is calmer.

**Simulated tics: a clever idea that backfired.** I added a guide mode that tells me on screen when to perform each tic, to generate training data. The model got worse: my simulated tics were about twice as big as the real ones, so it learned "big movement = tic".

**Re-mapping my own face.** With 59 real face tics, my first assumptions from 3 examples turned out wrong:
- My "cheek" tic is the corners of my mouth pulling up, like a half smile.
- My brow tic is a raise, not a frown.

**"Missed" tics weren't missed: my tics come in bursts.** 24 of 59 tics happen less than 1.5 s after another. The proposer's real coverage was 95%, not 75%. That changed how I score the model: by episode, like the clinical literature's "bouts".

**The honest wall.**
- The literature uses dozens of patients. I'm one person with ~35 tic episodes, and my tics look like my normal expressions.
- The best model finds about 40% of episodes, with too many false alarms.
- No pretrained tic model is public, because patient videos can't be shared.

So I wrote to the researchers (Lübeck and Bar-Ilan) whose papers I based the project on.

**A hypothesis that sounded right and wasn't.** "A tic is brief, a smile lasts," so I engineered features for how long a movement lasts, whether both sides of the face move and whether it returns. It didn't help (26% of episodes instead of 40%). The moments the system looks at are already brief, so tics and normal expressions last about the same. Another honest negative result.

**Asking the data instead of guessing.** Is it a data problem or an input problem? I ran a learning curve, training on 1, 2… 6 sessions. It rises, but slowly: the model gets better with more of my data, and it's still weak at telling a tic from any other sudden movement. I also cached the prepared data, so an experiment went from ~10 minutes to seconds. Lesson: build the tools that let you ask questions cheaply.

**Going to the raw geometry.** If the 52 blendshapes were hiding the tic, the 468 3D points of the face mesh shouldn't. I aligned every frame (removing head position, size and rotation) and let PCA find the main movement patterns. Result: no clear gain (0.64 → 0.67 combined, within the noise). The answer wasn't hidden in the input. My tics simply look like my normal expressions.

**Where it stands (Dec 4):** the manual counts and the dashboard work, and show I'm improving. The automatic detector is still not there. The levers left are more real data, richer input (3D face landmarks), or the researchers' pretrained network.

## Lessons I'd share
1. **Validate against your own ground truth**, and keep a decision log. Every number here can be traced back.
2. **Data quality beats model choice.** My biggest gains came from fixing labels, timestamps and the scoring, not from swapping algorithms.
3. **Report honest negative results.** "It doesn't work yet, and here's why" taught me more than a flattering number would have.
4. **Personal data is different.** Privacy shaped every decision: local only, no video stored in daily use.
5. **Building a tool for my own problem kept me curious** through every failure.

## Stack
Python · MediaPipe Face Landmarker · OpenCV · NumPy · scikit-learn (HistGradientBoosting, logistic regression) · leave-one-session-out evaluation · a self-contained HTML dashboard. All local, on a MacBook M1.
