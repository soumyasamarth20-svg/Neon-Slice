# NEON SLICE

A second gesture-controlled webcam game in the **NEON RALLY** visual universe.
Swipe your hand through neon shards to slice them. It is a 60-second score
attack, completely different from the tennis game.

## Play

Double-click `run.bat`. The first run installs what it needs (Python 3.12 and internet required).

The first time, show your palm to the camera. Wait for `TRACKING`, then hold an
open palm for about one second to start, or press `Enter`.

## Gestures

| Action | Gesture |
| --- | --- |
| Slice | Swipe your hand through shards |
| Focus / slow motion | **Pinch** thumb and index finger while you have energy |
| Start | Hold an open palm on the title screen |

Keyboard fallback: `ARROWS` / `WASD` move, `SHIFT` pinch, `ENTER` select,
`ESC` pause, `P` toggle camera preview, `M` mute, `F11` fullscreen.

## Rules

- **60 seconds** per run.
- Neon shards: **100 points** times your combo multiplier.
- Chain cuts quickly to build a combo (`x8` maximum).
- Multi-shard cuts earn a bonus.
- **Gold chrono shard:** `+2 seconds` and a burst of focus energy.
- **Red corrupted core:** `-5 seconds`, combo reset and a screen blast.
- Focus mode slows the shards while the clock keeps running.
- Best score is saved in `config/best.json`; player profiles, scores, rankings,
  and saved face/hand/gesture templates are stored in `config/profiles.json`
  (face thumbnails in `config/faces/`).

## Multi-User Leaderboard & Identity Lock

- **Shared Leaderboard:** Every player's high score is visible on the Title
  screen, the **Select Player** screen, the live **in-game standings** panel,
  and the **Run Complete** ranked comparison screen.
- **Select Before Playing:** Clicking **PLAY** (or holding an open palm on the
  title screen, or pressing `U`) opens the player picker so each player plays
  under their own profile.
- **Face, Hand & Gesture Lock:** Creating a **+ NEW USER** runs a quick two-step
  camera scan:
  1. **Face Scan** — saves your face descriptor & avatar thumbnail.
  2. **Hand & Gesture Scan** — saves your 21-point hand bone proportions, palm
     skin-color histogram, handedness, and signature gesture.
- During gameplay, MediaPipe tracks up to 4 hands and the identity matcher locks
  onto the registered player's hand. Any other person's hand entering the camera
  frame is **ignored** (`OTHER HAND IGNORED` badge in red on the preview) so it
  cannot disturb your slices. Press `R` on the Player Select screen to re-scan
  an existing profile, or `S` during scanning to skip into keyboard mode.

## Verification

Run the headless renderer/game smoke test:

```
.venv\Scripts\python.exe app_smoke.py
```

It renders `screenshots/title.png`, `gameplay.png`, `countdown.png` and
`gameover.png`, exercises a real polygon slice, and prints the result.

## Stack

Python 3.12, pygame-ce, MediaPipe HandLandmarker (pretrained, no training or
data collection), OpenCV webcam capture. Camera, tracker, gestures, smoothing,
audio and theme are shared with NEON RALLY; the slicing simulation, renderer and
state machine are new.
