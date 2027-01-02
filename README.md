# Factory Watchtower | Industrial v2

A Python-first industrial monitoring and incident intelligence proof of concept, built with NiceGUI. This is the current industrial v2 release, with pretrained vision models and optional fine-tuning pipelines.

## Dashboard walkthrough

https://github.com/user-attachments/assets/a479c09a-c7e1-407c-8ebe-aa049692a2d8

**[▶ Watch the narrated demo (2:10)](https://github.com/anujkr1404/Factory-Watchtower/releases/tag/industrial-v2-demo)** · [Download MP4](https://github.com/anujkr1404/Factory-Watchtower/releases/download/industrial-v2-demo/factory-watchtower-v2-walkthrough-natural-voice.mp4)

The walkthrough shows actual local inference, live restricted-item alerts and their cleared state, all four dashboard views, incident acknowledgement and saved operator notes, PDF export, and simulated RTSP streaming. It uses simulated conveyor footage, not a live factory deployment.

Actual local test screenshots, captured from the running application without the cursor or browser chrome. The video is the bundled simulated demo, and the incident history contains repeated local test runs.

### Operations — active monitoring
![Operations: multiple switches with stabilized tracking IDs](docs/screenshots/v2/operations-live.png)

### Operations — live restricted-item alert
![Live amber restricted item detected warning for a black switch while motion remains normal](docs/screenshots/v2/operations-restricted.png)

### Operations — abnormal motion and color policy
![Confirmed motion anomaly, multiple tracked switches, and a black switch marked CHECK](docs/screenshots/v2/operations-abnormal.png)

### Operations — completed recording
![Complete replay totals, last restricted detection and offline incident summary](docs/screenshots/v2/operations-completed.png)

### Production history
![Persistent production session summaries and switch counts](docs/screenshots/v2/history.png)

### Incident center
![Incidents with a selected motion anomaly and its annotated evidence snapshot](docs/screenshots/v2/incidents.png)

### Settings
![Inference settings, virtual RTSP controls, and successfully uploaded sample maintenance PDF](docs/screenshots/v2/settings.png)

## What's new

- **Operations:** NiceGUI control room with playback, upload and RTSP sources, multi-switch boxes, flow state, counts, estimated observed downtime, throughput, live color-policy alerts, rolling anomaly chart and connection health.
- **Virtual RTSP camera:** FFmpeg publishes the sample video to a loopback-only MediaMTX server. The same RTSP capture path handles reconnects; a bounded queue drops old frames rather than growing indefinitely.
- **Production history:** SQLite records independent monitoring sessions, color counts, coverage, observed abnormal duration and incident totals. Export CSV and compare sessions.
- **Incident center:** Persistent IDs, configured severity, source-relative start/last-observed time, related track IDs, evidence stills, acknowledgement/resolve workflow and operator notes.
- **AI analyst:** Gemini or OpenAI-compatible API, current or historical evidence selection, optional maintenance PDF/TXT/MD references with keyword retrieval, a deterministic offline evidence summary, PDF export. LLM errors cannot stop vision monitoring. No API key is required for offline use.

## Architecture

```mermaid
flowchart LR
  A[Video upload / sample / RTSP] --> B[Frame capture]
  B --> C[YOLO26n + track association]
  C --> D[Per-switch CNN-LSTM and motion guards]
  D --> E[Event persistence]
  C --> E
  E --> F[(SQLite + evidence snapshots)]
  C --> G[NiceGUI]
  E --> G
  F --> G
  F --> H[Optional LLM analyst]
  I[Optional maintenance reference] --> H
  H --> J[PDF report]
```

## Tech stack

Python 3.12, NiceGUI 4.2 (FastAPI and Vue/Quasar underneath), OpenCV, Ultralytics YOLO26n, PyTorch CNN-LSTM, SQLite, ECharts, FFmpeg, MediaMTX, Requests, ReportLab, pypdf, pytest. No custom React or JavaScript code.

## Setup and run

From the repository root, create the Python 3.12 environment, install dependencies, and start the app:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8510**.

Use `brew install mediamtx` on macOS for virtual RTSP. The local simulator uses the bundled FFmpeg executable from `imageio-ffmpeg`. Choose **Virtual RTSP** in Operations and click Start monitoring; the dashboard launches the simulator if port 8554 is free. Alternatively run `python -m industrial.virtual_camera` in a separate terminal and use `rtsp://127.0.0.1:8554/conveyor`. Stop the manually launched simulator with Ctrl+C. The simulator binds RTSP to loopback and disables other network listeners. It loops the sample continuously; it is **not actual live factory footage**. Use an authorized camera with the fixed R01-style view and 20 FPS output for an initial live test; arbitrary camera FPS/layouts require validation.

## Live restricted-item alerts

Configure **Permitted switch colors** in Settings before starting a session. If only red and green are permitted, a stabilized black-switch detection displays **Restricted item detected** and **BLACK not allowed (track ID)** in the amber notice beneath the Production status counters. The video also displays **CHECK** on the restricted track, and the Incident center saves a color-policy mismatch with evidence. The banner reacts independently of motion, clears when the restricted switch is no longer detected, and retains the last detected color, track and source time for review. A stopped or disconnected source does not show a stale active alert.

## Walkthrough

1. Operations: choose **Demo recording**, upload a supported MP4/MOV/AVI/MKV (up to 120 seconds and 200 MB), or select a virtual/authorized RTSP stream. When using a real camera, select **RTSP camera** and enter its URL in the field below the video; no simulator is required. Start monitoring. Red, green and black detections are displayed with tracked IDs; the default 0.5-second hold suppresses brief spikes.
2. Production history: inspect actual saved sessions and export CSV.
3. Incident center: select a row to view its incident still, track IDs, interval, recovery observation and review status. Save notes and workflow status if necessary.
4. Settings: CPU or MPS, persistence period, allowed colors, provider/model/API key, optional maintenance document (a two-page sample is included at `demo/conveyor-maintenance-sop.pdf`). Apply inference settings to the next run. The API key is not persisted. Only click Ask AI when permitted to share selected event evidence and matching document excerpts with the configured provider.
5. AI analyst: choose current or historical evidence, summarize without an LLM or enter a question for the configured provider. Download the PDF.

## Ready-to-run models and optional fine-tuning

The included `models/switch_detector.pt` (YOLO26n), `models/track_flow.pt` (per-switch CNN-LSTM) and `models/empty_belt_reference.jpg` are loaded directly. No new training or fine-tuning is required. The original annotated datasets remain in `dataset/` and reusable scripts in `training/`.

To train new weights without overwriting the shipped checkpoints:

```bash
python -m training.train_switch --data dataset/switches/data.yaml --weights models/switch_detector.pt --output runs/switch
python -m training.train_track_flow --data dataset/flow --detector models/switch_detector.pt --weights models/track_flow.pt --output runs/track_flow_v2
```

## Data, models and validation

The bundled 60-second video is a controlled synthetic composite from R01 imagery of the IPAD dataset ([project](https://ljf1113.github.io/IPAD_VAD/), [paper](https://arxiv.org/abs/2404.15033)). It depicts 12 switch passages and two inserted interruptions. Existing model weights are copied without retraining; the original annotated datasets and training pipelines remain in the repository unchanged. Related source imagery was used in previous model training/testing, so the sample is not independent field validation.

Verified local CPU execution on MacBook Air M2:
- Full 60-second replay: 1,200 analyzed frames, 12 tracked IDs, 5 red / 4 green / 3 black, 2 motion incidents and 3 color-policy incidents, 85.8% state coverage, 3.5 seconds of analyzed abnormal motion and 5.7 seconds observed idle. About 20 analysis FPS.
- Local virtual RTSP: actual stream decoded and analyzed; an interrupted publisher was automatically reconnected after restart. Dropped frames are tracked; no hardware validation.
- The incident list and evidence snapshots persisted across a dashboard restart. The sample maintenance PDF was successfully uploaded through the Settings UI and parsed into four reference chunks; representative keyword retrieval returned relevant sections.
- Earlier mixed concept detector test: 98.2% mAP50 and 91.9% mAP50–95, not field or end-to-end accuracy.
- Eleven automated tests: database persistence, incident workflow/uncertainty, RTSP input validation, reference retrieval, PDF, mocked LLM interaction, actual-model short replay, bundled sample SOP retrieval, and live restricted-item notice behavior. Test with `python -m pytest -q`. Live paid/free provider requests require your own configured API key; provider response was mocked for automated tests.

Model coverage counts observed normal, abnormal and idle samples; unscored/dropped frames are not normal. Abnormal duration is analyzed frame time, not certified physical downtime; track IDs can fragment during occlusion or reconnect. Production metrics use tracked IDs as a proxy for count/throughput, not independently calibrated output. Severity is a configured incident class. No physical root cause established. This application is not a safety-rated controller or a replacement for PLC/interlock systems.

## Local workspace

```
Factory-Watchtower/
  app.py                     # NiceGUI dashboard entry point
  industrial/               # acquisition/worker, store, virtual camera, analyst, report
  watchtower/               # reused vision and language runtime
  training/                 # original reusable training scripts
  models/                   # existing model weights
  dataset/                  # annotated fine-tuning datasets
  docs/                     # dashboard screenshots
  demo/                     # sample input video
  tests/
  runtime/                  # ignored: local SQLite, uploads, evidence stills
  requirements.txt
```

Uploaded copies and evidence snapshots older than seven days are cleaned on app startup. Database history is preserved. No original user files are deleted. The app is intended for a single trusted local operator and binds to loopback, with no production authentication or authorization layer. Add proper authentication, per-camera calibration, audit policy, secure secrets and deployment hardening before exposing it beyond localhost.

Software remains [AGPL-3.0](LICENSE). [Ultralytics licensing](https://www.ultralytics.com/license) and applicable upstream IPAD image/data terms continue to apply; no separate license for third-party imagery is asserted. Previous version: [v1 rollback tag](https://github.com/anujkr1404/Factory-Watchtower/tree/streamlit-v1-2027-01-02).
