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

![Full dashboard with detected switches and flow results](docs/screenshots/dashboard-monitoring.png)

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

The repository includes the required model artifacts and annotated demo dataset. No original IPAD dataset is bundled. Source-derived assets retain their applicable upstream terms and attribution; the software license does not relicense third-party imagery.

Run from the repository root:

```bash
python -m streamlit run app.py
```

Open **http://127.0.0.1:8501**. Upload `demo/60-second-demo.mp4` or a supported local video, use CPU or MPS, and click Start detection. For this model, use the same fixed-camera conveyor viewpoint. Recordings up to 120 seconds are accepted and processed at 20 analysis frames/s. Arbitrary camera layouts and factory conditions require fresh validation.

To enable incident analysis, open AI assistant setup, select the provider, enter the model identifier (for example, `gemini-3.5-flash-lite`) and provide your own API key. No key is needed for computer vision. Credentials remain in the app session; never commit them.

## Training and evaluation

The two reusable pipelines in `training/` consume the annotated datasets already organized in `dataset/`. The bundled checkpoints allow immediate inference; training is optional.

```bash
# Fine-tune the switch detector on the included YOLO labels.
python -m training.train_switch --data dataset/switches/data.yaml \
  --weights models/switch_detector.pt --output runs/switch

# Train or fine-tune the temporal predictor on normal switch trajectories.
python -m training.train_track_flow --data dataset/flow \
  --detector models/switch_detector.pt \
  --weights models/track_flow.pt --output runs/track_flow_v2
```

The YOLO dataset has 840 train, 180 validation, and 180 test images, with labels for each visible object (empty labels for background-only frames). The flow dataset has contiguous normal training clips, validation clip 05, and two testing clips with binary frame-level labels. The pipelines write separate checkpoints under `runs/`; the bundled runtime weights are not replaced automatically. The included one-minute recording is the demonstration source, not an independent field benchmark.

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
├── training/               # Two reusable training pipelines
├── docs/                   # Methodology and dashboard screenshots
├── dataset/                # Annotated YOLO and flow datasets
├── demo/                   # 60-second demo recording
├── models/                 # Trained detector and temporal checkpoints
├── requirements.txt
└── .streamlit/config.toml
```

## License and attribution

- IPAD: Liu et al., *IPAD: Industrial Process Anomaly Detection Dataset* ([paper](https://arxiv.org/abs/2404.15033), [project](https://ljf1113.github.io/IPAD_VAD/), [repository](https://github.com/LJF1113/IPAD)). The original IPAD collection is not bundled. The demo and annotations are derived from R01; source imagery remains subject to applicable upstream terms, separate from the software license.
- [Ultralytics licensing](https://www.ultralytics.com/license): YOLO is offered under AGPL-3.0 and Enterprise licensing. Factory Watchtower software is released under [AGPL-3.0](LICENSE); the upstream model and source-data terms continue to apply. No separate license for third-party imagery is asserted by this repository.
- This project is an engineering proof of concept, not a certified production safety system.

