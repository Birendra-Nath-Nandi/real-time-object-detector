# Real-Time Object Detector

[![tests](https://github.com/Birendra-Nath-Nandi/real-time-object-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/Birendra-Nath-Nandi/real-time-object-detector/actions/workflows/tests.yml)

Live object detection from a webcam window: every object the model recognises gets a box in
its class colour, and a solid chip with the class name and confidence. YOLO on PyTorch,
OpenCV for capture and drawing, everything on your own machine. A GPU is used if present,
but the reference machine has none and the project is tuned for CPU-only laptops.

| | |
|---|---|
| **Model** | `yolo26n` (Ultralytics, COCO, 80 classes: person, car, cup, laptop, chair, ...) |
| **Runs on** | Windows 11, Python 3.15, CPU only (Intel i5-1235U, Iris Xe, no CUDA) |
| **Measured live rate** | 12.1-12.3 FPS at 1280x720 capture, 20.8-20.9 FPS with `--every 2` |
| **Needs** | a webcam (or a video file, or `--synthetic` for no camera at all) |

> **What this honestly is:** a small, carefully built wrapper around a pre-trained model.
> It is not a training pipeline, it does not know classes outside COCO, and it is not a
> 30 FPS real-time detector on this hardware (see [Performance](#performance) for the
> measurements and [Why it is not 30 FPS](#why-it-is-not-30-fps) for the reason).

---

## Quick start

```bat
start.bat                REM interactive menu
start.bat verify         REM ~10-second check: test suite, then 200 frames, no camera
start.bat camera         REM live webcam detection
```

`start.bat` creates `venv\`, installs `requirements.txt` on first use, and needs nothing
else. On first run the model (`yolo26n.pt`, ~6 MB) is downloaded once by Ultralytics.

Without the launcher, from the project root:

```bat
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python -m src                       REM webcam
venv\Scripts\python -m src --synthetic           REM no camera needed
```

Press **q** in the window to stop. The keys are listed in the overlay itself:

| key | action |
|---|---|
| `q` / `Esc` | quit |
| `f` | fullscreen |
| `m` | mirror the view (default on, like a selfie camera) |
| `c` | show / hide confidences |
| `l` | show / hide the class legend |
| `s` | save a screenshot to `output\` |
| `h` | show / hide the key map |

When the window closes, the console prints what happened: frames, average FPS, mean and
p95 inference time, peak object count and how many of each class were seen.

---

## What you get on screen

![Detected sample scene](docs/sample_scene_annotated.png)

That is `samples/sample_scene.png` with three detections: `person 0.70`, `laptop 0.63`,
`cup 0.54`, and nothing else - the photo's backpack, chair and second cup never cleared the
0.30 threshold. That is the honest result, not a cherry-pick. (The image was rendered by
replaying those three boxes through `src.ui.annotate_frame`, the same drawing code the live
window uses; the FPS line reads 0.0 because it is a still frame, not a measurement.)

The layout rules visible here:

- the `laptop` box spans almost the whole frame, so its chip cannot sit above it; it takes the
  top-left corner, while `person` and `cup` get the space directly above their own boxes;
- no chip covers another box - the `cup` chip sits inside the cup box, clear of the person;
- the legend bottom-right lists each class once and keeps its colour.

On a live frame the window shows:

- boxes in each class colour, largest first so a small object inside a big one keeps its outline;
- solid label chips above each box (`person 0.72`), drawn after all boxes so a neighbour can never
  cover a label. A chip that would land on another box or another chip steps down until it finds
  clear space, so crowded frames stay readable. With the mirrored view on, chips grow left from
  the right edge of the box so they stay next to the object;
- a top-left panel with FPS, inference time and object count;
- a bottom-right legend: one chip per class currently visible, with its count;
- a key map in the bottom-left corner until you hide it.

---

## Project structure

```
real-time-object-detector/
  config.json          everything tunable, in one file
  requirements.txt     torch, ultralytics, opencv-python, numpy, pillow, pytest
  start.bat            menu + shortcuts (verify, camera, video, image, batch, ...)
  yolo26n.pt           weights, downloaded on first run (git-ignored)
  docs/                the annotated screenshot shown above
  samples/             one reference photo used by the README and the tests
  src/
    __init__.py        public API
    __main__.py        so `python -m src` works like `python -m src.demo`
    config.py          config.json -> typed Settings, CLI overrides, validation
    palette.py         one fixed colour per COCO class, contrast-aware label ink
    detector.py        the only module that imports Ultralytics
    engine.py          per-frame inference, FPS metering, EMA smoothing
    drawing.py         boxes and label chips
    hud.py             performance panel, legend, key map
    ui.py              the shared display loop + summary of the run
    video_io.py        webcam / video file / synthetic scene, behind one interface
    demo.py            the main program (and --synthetic)
    image.py           annotate still images
    batch.py           annotate a folder, write detections.csv
    camera_check.py    find the working camera index and backend
    benchmark.py       measure this machine, reproducibly
    logging_setup.py   console logging
  tests/               48 tests, no camera required
  output/              screenshots, recordings, CSVs (git-ignored)
```

Each module has one job. `detector.py` is the only place that touches Ultralytics, so
swapping the model library is a one-file change; `video_io.py` is the only place that knows
about cameras, so `--synthetic` and `--video` are just other sources; `ui.py` owns the loop,
which is why the image, batch and video tools all produce exactly the same overlays.

---

## Performance

All numbers below were measured on this machine, not estimated:

```
Intel i5-1235U (12 logical cores), Intel Iris Xe (no CUDA), 15.7 GB RAM,
Windows 11, Python 3.15.2, torch 2.15.0+cpu, ultralytics 8.4.229, opencv-python 5.1.0,
config.json defaults (imgsz 640, conf 0.30, torch_threads 10).
```

### Where the milliseconds go

`venv\Scripts\python -m src.benchmark --sizes 640 480 320 --runs 40 --seconds 8 --soak 5`
(1280x852 photo, CPU warmed up first so the measurement is not flattered by a boost clock):

```
model          imgsz    pre   infer   post   total     p95    FPS  sustain
--------------------------------------------------------------------------
yolo26n.pt       640    1.4    49.3    1.1    52.6    64.8   19.0     15.6
yolo26n.pt       480    1.5    39.5    1.1    42.9    45.9   23.3     21.9
yolo26n.pt       320    0.9    27.0    1.0    29.7    32.9   33.6     33.0
```

All times are milliseconds per frame. `FPS` is `1000 / total`; `sustain` is frames actually
completed in a wall-clock window. Pre- and post-processing are noise (<2 ms); the network is
everything. Changing `imgsz` is therefore the only lever that matters.

### What the camera sees

`venv\Scripts\python -m src.demo --max-frames 180`, then again with `--every 2`:

```
run 1  --every 1: 12.1 fps, 180 frames in 14.9s, inference 70.6 ms mean / 79.1 ms p95
run 1  --every 2: 20.9 fps, 180 frames in  8.6s, inference 67.6 ms mean / 71.2 ms p95
run 2  --every 1: 12.1 fps, 180 frames in 14.9s, inference 70.7 ms mean / 98.1 ms p95
run 2  --every 2: 20.9 fps, 180 frames in  8.6s, inference 67.3 ms mean / 72.2 ms p95
run 3  --every 1: 12.3 fps, 180 frames in 14.7s, inference 69.7 ms mean / 75.0 ms p95
run 3  --every 2: 20.8 fps, 180 frames in  8.7s, inference 68.0 ms mean / 74.4 ms p95
```

Six runs alternating the two settings so thermal drift cannot favour either. 1280x720 from
the webcam, mirrored window, legend on. `--every 2` nearly doubles the window's frame rate
at identical inference cost, because half the frames skip the network entirely and reuse the
previous boxes (the HUD then says `(reused boxes)`).

Reproduce with a small loop over the two settings - three runs each is enough to see the
spread is about 0.2 fps.

### Synchronous capture costs ~66 ms

For a while this project reported ~5 FPS and blamed the camera. It was not the camera.
`cv2.VideoCapture.read()` is synchronous: it waits for the *next* frame. On Windows/DSHOW
that wait was 66 ms (15 FPS), and it was paid on top of every inference. MSMF delivers 30 FPS
at 1280x720, so the backends are probed in the order **msmf, dshow, any**; the console line
`Camera 0 open via msmf at 1280x720` tells you which one won.

### CPU threads: a false start, recorded

An early live-loop comparison suggested `--threads 10` was 30% faster than 8 (16.4 vs 12.5
FPS). Repeating it properly says otherwise:

| PyTorch threads | live FPS, 6 alternating runs | isolated inference, 2 reps |
|---|---|---|
| 8 | 12.4 median (11.8-12.6) | 69.1, 72.5 ms |
| 10 (config default) | 12.3 median (10.4-12.4) | 70.9, 71.8 ms |
| `--threads 0` (leave torch alone) | - | 78.3, 68.8 ms |

No real difference: the earlier 16.4 (and a matching 12.5 for 8 threads) came from single runs
on a machine that was not yet warm, and neither survived repetition. `performance.torch_threads`
stays at 10 because it matches the physical core count and has never measured worse, but it is
not a speed-up and the README does not claim one. One measurement is not a measurement.

### Why it is not 30 FPS

Profiling one inference (`torch.profiler`, 640x640) attributes 28.6 ms per iteration to
`aten::mkldnn_convolution` and 8.2 ms to `aten::silu_`, i.e. convolutions and their SiLU
activations. The machine is not idle-starved either: it holds ~7.7 of 12 logical cores busy
during inference. This is simply what a 640x640 CNN costs on a 15 W laptop CPU.

What was tried, and what it bought:

| change | effect |
|---|---|
| `imgsz 640 -> 480` | 15.6 -> 21.9 sustained FPS |
| `imgsz 640 -> 320` | 15.6 -> 33.0 sustained FPS, at half the resolution the model sees |
| `yolo26n` -> `yolov8n` | no gain: 13.8 vs 14.1 FPS on a photo, 14.0 vs 13.7 on live frames |
| `--every 2` | ~2x wall-clock FPS, boxes visibly lag motion |
| ONNX Runtime | not possible on Python 3.15: no wheel exists yet |

---

## Configuration

`config.json` is the single source of truth. Every command-line flag overrides it for one run.
Unknown keys are rejected, so a typo (`confidance`) fails immediately instead of being ignored,
and all problems are reported at once.

```json
{
  "model": {
    "weights": "yolo26n.pt",
    "confidence": 0.30,
    "iou": 0.45,
    "imgsz": 640,
    "max_detections": 40,
    "device": "auto"
  },
  "camera": {
    "index": 0,
    "backend": "auto",
    "width": 1280,
    "height": 720,
    "fps": 30
  },
  "display": {
    "window": "Real-Time Object Detector",
    "fullscreen": false,
    "mirror": true,
    "box_thickness": 2,
    "font_scale": 0.6,
    "show_confidence": true,
    "show_fps": true,
    "show_stats": true,
    "show_legend": true
  },
  "performance": {
    "track": false,
    "tracker": "bytetrack.yaml",
    "ema_smoothing": 0.0,
    "torch_threads": 10
  }
}
```

Common flags, accepted by every script:

| flag | meaning |
|---|---|
| `--weights yolo11s.pt` | any Ultralytics model (bigger = more accurate, slower) |
| `--conf 0.4` | confidence threshold |
| `--imgsz 480` | inference size; the main speed knob |
| `--device auto\|cpu\|cuda\|mps\|0` | `auto` picks CUDA, then MPS, then CPU |
| `--threads N` | PyTorch CPU threads (`0` = leave PyTorch alone) |
| `--every 2` | detect every Nth frame, reuse boxes in between |
| `--config other.json` | use a different config file |

---

## Other entry points

| command | what it does |
|---|---|
| `python -m src` (same as `python -m src.demo`) | webcam, live window |
| `python -m src.demo --video clip.mp4 --save out.mp4` | video file to video file (no camera, mirroring off) |
| `python -m src.demo --synthetic --no-window --max-frames 200` | headless; proves the pipeline |
| `python -m src.image photo.jpg` | `output/photo_detected.png` |
| `python -m src.batch data\images output\batch` | annotated copies + `detections.csv` |
| `python -m src.camera_check` | which index/backend actually delivers frames, and at what size |
| `python -m src.benchmark` | the table above, on your machine |
| `python -m pytest` | the test suite |

`python -m src.camera_check` is worth running first on a new machine: it prints, per index and
backend, whether a frame arrived, how long it took, and what size the camera actually
delivered (a camera asked for 1280x720 that quietly gives 640x480 explains a lot).

---

## Tests

```
venv\Scripts\python -m pytest           # 48 tests, 5-10 s with the model, ~1.3 s without
venv\Scripts\python -m pytest -m "not slow"   # skip the 4 tests that load the model
```

What they check:

- **palette** - every COCO class has a colour, it is stable, unknown classes still get a visible
  colour, and the label ink is always readable on the chip (`>80` luma apart);
- **drawing** - drawn on real pixels: the border is exactly the class colour, nothing is painted
  outside a box, chips sit above a box but move inside it at the top edge, a chip never lands on a
  neighbouring box, a full-frame box does not bury the labels inside it, mirrored chips anchor to
  the right, a nested box keeps its border, empty input is a no-op;
- **config** - the shipped file loads, a missing `--config` file is an error, an unknown key is
  rejected, out-of-range values and bad backends are rejected, and every problem is reported at
  once;
- **engine** - detections are labelled and counted, `--every 2` really skips the model call, EMA
  smoothing lags a sudden jump instead of snapping, and is a no-op when disabled;
- **pipeline** - the synthetic scene draws frames whose boxes match the shapes, the display loop
  runs headless and reports honest counters, `annotate_frame` only changes pixels where it draws,
  a video file round-trips, a missing video fails with a clear message, the CLI rejects
  nonsense;
- **model** (slow) - COCO names, integer boxes inside the frame, and the reference photo
  really does contain a person.

---

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `Could not open camera 0` | another app has the camera (Teams, Zoom, Phone Link). Close it, or run `start.bat camera-check`. |
| Camera works but is 5-7 FPS | a backend other than MSMF was used. `start.bat camera-check` shows which; force one with `--camera-backend msmf`. |
| Camera gave 640x480 instead of 1280x720 | the camera refused the size; the console says so explicitly. Set `camera.width/height` to something it supports. |
| Everything is slow | lower `model.imgsz` (480 or 320), or `--every 2`. The benchmark tells you what your machine can do. |
| Model download fails | no internet on first run. Download `yolo26n.pt` (or any Ultralytics `.pt`) into the project root and point `model.weights` at it. |
| `No module named ultralytics` | the venv was not used. Run `start.bat setup`. |
| Window opens then closes | the source ended: a short video, or `--max-frames`. |

---

## Limitations

- **80 classes only.** COCO covers people, vehicles, furniture, some animals, some kitchen
  items. It does not know your face, your tools, or anything it was not trained on.
- **Small and distant objects are missed.** YOLO-n at `imgsz 640` is unreliable on objects only
  a few dozen pixels tall; in the sample scene the backpack and chair did not clear the 0.30
  threshold, and no lower setting was tuned to make them appear.
- **No depth, no identity.** A box says "there is a person here", not who or how far away.
  Tracking (`performance.track`) is off by default; it adds per-frame cost and IDs reset on loss.
- **CPU-only speed.** 12-22 FPS depending on `--every`, on this hardware. A CUDA GPU would
  change this completely; the code path is the same (`--device auto`).
- **Synthetic mode proves nothing about detection.** It reports boxes it drew itself, labelled
  `sprite`. It is a test of the plumbing, never evidence of model quality.
- **Windows-first.** The camera backend names (`msmf`, `dshow`) are Windows-specific; elsewhere
  `--camera-backend auto` falls back to the platform default.

---

## Increasing the rate

In rough order of effect for this hardware:

1. `"imgsz": 480` in `config.json` - 21.9 instead of 15.6 sustained FPS, at the cost of fine detail.
2. `start.bat camera --every 2` - 20.8-20.9 instead of 12.1-12.3 FPS in the window; boxes update
   every other frame and lag quick motion.
3. A GPU (`--device 0`): the same code path, an order of magnitude faster.
4. Move capture to a background thread. Not implemented here, because MSMF already delivers
   30 FPS at 1280x720 while inference takes ~70 ms - the camera is not the bottleneck, so
   overlapping it would change nothing measurable on this machine.

## Licence and credits

The code in this repository is MIT licensed (see [LICENSE](LICENSE)). That does not change the
terms of the libraries it builds on:

- **Ultralytics YOLO** - AGPL-3.0. The weights (`yolo26n.pt`) are *not* in this repository;
  Ultralytics downloads them on first run. Deploying this project commercially means checking
  their licence, not just this one.
- **OpenCV** - Apache-2.0. **PyTorch** - BSD-3-Clause.

The reference photo in `samples/` is the image this project was designed against, kept so the
README and one test can be reproduced exactly.
