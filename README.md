# Factory Watchtower

**Computer vision and generative AI for conveyor-line monitoring.**

Factory Watchtower is a Python-based proof of concept that analyzes an uploaded conveyor video, detects and tracks switches, evaluates motion, and turns structured incident evidence into a readable report. The dashboard is designed around one screen: the monitored video, production status, and AI incident analyst.

![Factory Watchtower dashboard: video upload and monitoring controls](docs/screenshots/dashboard-upload.png)

## Features

- Local video upload, playback, and frame inspection with detection overlays.
- YOLO26n object detection for red, green, and black switches.
- Persistent identity tracking across frames; one count per tracked switch passage.
- Per-switch CNN–LSTM motion prediction with explicit low-speed and reverse-motion checks.
- Configurable alert persistence, color policy, and inference device.
- Idle, normal, abnormal and unscored motion states.
- Optional Gemini or OpenAI-compatible language model for evidence-grounded analysis.
- Downloadable incident PDF and machine-readable JSON evidence.

## Dashboard walkthrough

| Section | What it does |
|---|---|
| Monitoring setup | Upload an MP4/MOV/AVI/MKV recording; adjust playback speed, permitted colors, minimum alert duration, and inference device. |
| Conveyor video | Runs detection on source frames, overlays switch boxes and track IDs, and displays flow state. Start a new analysis or replay a completed one. |
| Live production status | Shows the current state, motion score, tracked switch counts, coverage, and alert timeline. The line chart uses normalized anomaly score; the dashed line is the alert threshold. |
| AI incident analyst | Ask questions about completed detection evidence or generate an incident report using a configured LLM. |
| Results & export | Reviews recording and incident summaries, downloads the vision evidence as JSON, and exports the AI report as PDF. |

![Production status from analyzed recording](docs/screenshots/production-status.png)

For local review, the complete capture showing the actual uploaded video, bounding boxes, graph, counts and AI controls is retained as `docs/screenshots/local-dashboard-monitoring.png`. Derived-media captures are not staged for public redistribution until the upstream terms are confirmed.

## Architecture

```mermaid
flowchart LR
  A[Uploaded recording] --> B[OpenCV decode and 20 FPS normalization]
  B --> C[YOLO26n switch detector]
  C --> D[Multi-object association and stable color voting]
  D --> E[Per-track position and velocity history]
  E --> F[Temporal CNN-LSTM motion predictor]
  F --> G[Motion guards and persistence filter]
  D --> H[Counts and color policy]
  G --> I[Structured incident evidence]
  H --> I
  I --> J[Streamlit dashboard]
  I --> K[Optional LLM analyst]
  K --> L[Incident PDF]
  I --> M[Evidence JSON]
```

### Model and strategy

**Switch recognition.** Fine-tuned YOLO26n identifies each visible switch and predicts its color. A camera-specific conveyor ROI and class-agnostic duplicate suppression help reject spurious boxes. Distinct detections are associated by proximity and tracking evidence; color votes stabilize the label across frames.

**Conveyor flow.** The active temporal model is an independent per-switch CNN–LSTM predictor, trained on normal motion windows. It observes position, dimensions, horizontal and vertical displacement, and estimates expected velocity. Prediction residuals and explicit low-speed/reverse-motion checks are combined into a normalized anomaly score. A configurable hold period (0.5–3 seconds) suppresses brief spikes. The empty-belt reference separates observed idle scenes from unscored motion. A switch without adequate history is not presumed normal.

**Incident analysis.** A configured LLM receives only structured counts, frame intervals, observed colors, scores, and model uncertainty. It summarizes evidence and recommends human-review steps; it cannot control factory machinery or establish a physical root cause from incomplete evidence.

### Annotation and data preparation

The original R01 sequences come from the [IPAD industrial process anomaly detection dataset](https://ljf1113.github.io/IPAD_VAD/) by Liu et al. The fixed camera view makes foreground segmentation and connected components useful for initial switch-box annotation. Colors were assigned from categorized images and reviewed. The expanded local demo footage is a controlled **synthetic composite of R01 imagery**, with known switch paths and interruptions; exact boxes and frame-level flow labels come from the generator. It is not a captured factory event stream.

The local 60-second demonstration contains 1,200 frames, 2,129 box annotations, and 12 switch passages. It includes one to three simultaneous objects, empty-belt intervals, and two inserted motion interruptions. The augmented YOLO dataset contains the original selected frames and additional synthetic frames; related source imagery appears in splits. The trained flow predictor uses normal trajectory windows and a separate normal-validation segment; synthetic interruptions are evaluated separately from training.

See [annotation strategy](docs/ANNOTATION_STRATEGY.md) for detailed operations, functions and YOLO coordinate conversion.

## Technology stack

| Layer | Technology |
|---|---|
| Language and interface | Python 3.12, Streamlit |
| Image/video processing | OpenCV, NumPy |
| Object detection | Ultralytics YOLO26n |
| Temporal learning | PyTorch, 1D CNN and LSTM |
| Tracking and decision layer | Distinct-box association, temporal color votes, persistence rules |
| Visualization | Plotly, pandas |
| Language model | Gemini API or OpenAI-compatible API using Requests |
| Reports | ReportLab, JSON |
| Local acceleration | CPU or Apple Metal/MPS |

## Setup

Clone the repository and create a virtual environment.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Alternatively, use `python -m venv .venv` and `python -m pip install -r requirements.txt`.

Provide authorized local camera-specific model artifacts as described in [models/README.md](models/README.md):

- `models/switch_detector.pt`
- `models/track_flow.pt`
- `models/empty_belt_reference.jpg` (optional; without it, idle is not inferred from absent detections).

Local demonstration media and trained/derived artifacts are excluded from the public Git file list pending confirmation of redistribution rights; the required files remain in the local review folder on the development machine.

Run from the repository root:

```bash
python -m streamlit run app.py
```

Open **http://127.0.0.1:8501**. Upload a supported video, use CPU or MPS, and click Start detection. For this model, use the same fixed-camera conveyor viewpoint. Recordings up to 120 seconds are accepted and processed at 20 analysis frames/s. Arbitrary camera layouts and factory conditions require fresh validation.

To enable incident analysis, open AI assistant setup, select the provider, enter the model identifier (for example, `gemini-3.5-flash-lite`) and provide your own API key. No key is needed for computer vision. Credentials remain in the app session; never commit them.

## Training and evaluation

Training code is retained as reusable modules in `training/`. Obtain the source data through its authorized source and prepare the expected image/label layouts before running:

```bash
# Optional original single-object flow baseline
python -m training.train_flow --data R01 --output models/original_flow

# Augmentation preparation from local, authorized original and synthetic datasets
python -m training.prepare_augmented_training

# Fine-tune detector on the prepared split directories
python -m training.train_switch --data augmented_training/switch-detection/data.yaml \
  --weights yolo26n.pt --output models/switches_augmented
cp models/switches_augmented/demo/weights/best.pt models/switch_detector.pt

# Train and validate the active per-switch model on normal trajectories
python -m training.train_track_flow
```

The optional generation and annotation-viewer utilities require a locally prepared switch manifest; raw IPAD and derived image sets are not shipped. Keep train, validation, and test recordings separate, and do not use synthetic demo results as a production accuracy claim.

### Local concept validation

| Measure | Result |
|---|---:|
| YOLO mixed concept test mAP50 | 98.2% |
| YOLO mixed concept test mAP50–95 | 91.9% |
| Per-track CNN–LSTM, best validation epoch | 65 |
| Full one-minute local replay | 12 switch passages; both inserted interruptions detected |
| Observed state coverage (includes idle) | 85.8% |

The full replay used a half-second persistence filter and included source-related demonstration frames. Scores and alerts are predictions, not production acceptance decisions. The active flow model intentionally leaves unreliable observations unscored.

## Project structure

```text
Factory-Watchtower/
├── app.py                  # Streamlit entry point
├── watchtower/             # Runtime inference, upload, LLM and PDF export
├── training/               # Reusable data preparation and training modules
├── docs/                   # Methodology and dashboard screenshots
├── demo/                   # Local recording instructions
├── models/                 # Local checkpoint setup (artifacts excluded from Git)
├── tests/                  # Smoke tests for portable functionality
├── requirements.txt
└── .streamlit/config.toml
```

## Attribution and redistribution

- IPAD: Liu et al., *IPAD: Industrial Process Anomaly Detection Dataset* ([paper](https://arxiv.org/abs/2404.15033), [project](https://ljf1113.github.io/IPAD_VAD/), [repository](https://github.com/LJF1113/IPAD)). The project page licenses its website under CC BY-SA 4.0; separate dataset and derived-media redistribution terms should be confirmed before publicly sharing the recording, source images or derived weights.
- [Ultralytics licensing](https://www.ultralytics.com/license): YOLO is offered under AGPL-3.0 and Enterprise licensing. Confirm the appropriate licensing path before distributing the integrated project. No third-party dataset license is asserted by this repository.
- This project is an engineering proof of concept, not a certified production safety system.

