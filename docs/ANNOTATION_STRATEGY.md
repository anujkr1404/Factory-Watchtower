# Factory Watchtower — Automatic Bounding-Box Annotation

## 1. What we needed to annotate

IPAD R01 contains sequences of conveyor images and binary frame-level anomaly labels for its test recordings. Those labels identify **when** an operation is abnormal, not **where** the switches are. They do not contain bounding boxes or red/green/black object classes.

For the switch detector, we therefore prepared a separate YOLO object-detection dataset. We selected 300 images from R01, organized them by color, and generated one automatic bounding box for each switch. The original R01 files were not modified.

The later 60-second synthetic video uses a different annotation method, described in Section 8.

## 2. Why automatic annotation worked in R01

The camera remains approximately fixed. The green conveyor belt fills a consistent strip of the frame, and a switch passes across that strip. This makes the belt a predictable background against which we can isolate foreground objects. The algorithm does **not** need a trained YOLO model, manual bounding boxes, or frame-level anomaly labels to locate the switch.

Workflow:

```text
Read image → limit analysis to conveyor ROI → separate foreground from belt
           → clean binary mask → identify connected foreground regions
           → choose plausible switch component → bounding rectangle
           → attach known color class → normalize coordinates → YOLO .txt
```

Important: this is foreground segmentation **within each image**, not principally tracking the change from one frame to the next. It can also locate a stopped switch, because the switch still differs visually from the belt.

## 3. Libraries and functions

| Library | Role | Relevant functions |
|---|---|---|
| NumPy | Image arrays, pixel color tests, masks, coordinate arithmetic | `np.asarray`, `np.where`, `astype`, `np.ones`, array slicing |
| SciPy (`scipy.ndimage`) | Connected components and binary-mask cleanup in the original annotation approach | `label`, `find_objects`, `binary_closing`, `binary_opening` |
| Pillow (PIL) | Read original JPEGs and create visual review contact sheets | `Image.open`, `convert`, `ImageDraw.rectangle`, `ImageDraw.text` |
| OpenCV (`cv2`) | Equivalent foreground segmentation operations; also used by the flow pipeline and later synthetic generator | `imread`, `cvtColor`, `morphologyEx`, `connectedComponentsWithStats`, `boundingRect`, `rectangle`, `imwrite` |
| Python standard library | Read class folders, manage file paths and write labels/manifests | `pathlib.Path`, `csv.DictWriter` |

The original one-off annotation generator is not retained as a separate source script in this project. Its verified strategy is recorded in `switch-detection/README.md` and `switch-detection/manifest.csv`. The function names above express the original NumPy/SciPy workflow and its OpenCV equivalent; the runnable OpenCV example below is a reproducible implementation of the method, not a claim that the original one-off script used these exact threshold values.

## 4. Detailed pipeline

### Step A — Load an image and define the region of interest (ROI)

R01 frames are 256 × 256 pixels. A full image includes tools, cables and the conveyor structure. Those objects can have similar colors to the switches, so processing the entire image would create false candidates.

Restrict processing to the strip containing the switches. A suitable starting region for this fixed camera is approximately rows 65 through 145. Verify the range visually on the relevant clip, especially if the camera moves.

```python
img = cv2.imread("frame.jpg")  # BGR order, not RGB
height, width = img.shape[:2]
roi = img[65:145, :]
```

### Step B — Find pixels that are unlike the conveyor

A green belt normally has a stronger green channel than the red channel. Switches contain dark body pixels, metal terminals and colored tops, so their color or intensity often differs from the belt. Convert the image to a NumPy array of signed values before channel subtraction to avoid unsigned integer underflow.

A useful logic is:

- Green/red channel difference is smaller than expected for the belt.
- Blue is stronger than green, as on a dark switch body.
- Green intensity is very low, as on a dark or black component.
- Exclude very bright reflections or other unsuitable background pixels.
- Keep only pixels in the conveyor ROI.

The illustrative threshold below is based on the foreground mask in the current `train_flow.py`, which uses the same camera-specific principle. It is not a universal color detector.

```python
b, g, r = img.astype(np.int16).transpose(2, 0, 1)
mask = (((g-r) < 23) | ((b-g) > 12) | (g < 65)) & (g < 168)
mask[:65] = False
mask[145:] = False
mask = mask.astype(np.uint8) * 255
```

The output is a binary mask: white pixels are foreground candidates, black pixels are background. Notice that a white region does not automatically mean a switch; it could also be noise or a reflection.

### Step C — Clean the mask

Real images contain noisy and disconnected pixels. Morphological operations help create contiguous component shapes.

- **Closing** (dilation then erosion) connects nearby foreground pixels and fills small holes.
- **Opening** (erosion then dilation) removes small isolated spots.
- A 3 × 3 kernel is a reasonable starting point for these low-resolution images.

```python
kernel = np.ones((3, 3), dtype=np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
```

Equivalent SciPy operations: `scipy.ndimage.binary_closing` and `binary_opening`.

### Step D — Find connected components and choose the plausible switch

A connected component is a group of adjacent foreground pixels. OpenCV provides each component's location, width, height, area, and centroid; SciPy's `label` and `find_objects` provide equivalent region labeling and slices.

```python
n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
candidates = []
for i in range(1, n):  # 0 is background
    x, y, w, h, area = stats[i]
    if 9 <= w <= 62 and 12 <= h <= 60 and area >= 75:
        candidates.append((area, x, y, w, h))
```

These approximate size filters reject tiny specks and large background regions. In original R01, one switch was expected at a time, so choosing the largest plausible component was a workable shortcut. For simultaneous switches, keep each distinct plausible component; do not simply choose the largest.

### Step E — Generate the bounding rectangle

For each selected component, the bounding rectangle is the smallest axis-aligned rectangle that encloses its pixels. The connected-component statistics already supply its `x, y, width, height`. Alternatively, pass a component mask to `cv2.boundingRect`, or find its contour with `cv2.findContours` then call `cv2.boundingRect(contour)`.

A small amount of padding includes the switch extremities and reduces the chance of cutting off terminals. Clip the padded rectangle to the image boundaries.

```python
if candidates:
    _, x, y, w, h = max(candidates)
    padding = 2
    x1, y1 = max(0, x-padding), max(0, y-padding)
    x2, y2 = min(width, x+w+padding), min(height, y+h+padding)
```

The original annotations include padding and were inspected via contact sheets. If a box includes part of another switch or misses part of its body, correct it manually before using it as training ground truth.

### Step F — Add the color label

The location algorithm does not need to determine red versus green versus black. The original 300 images had already been categorized into color folders. The annotation generator used the folder's known label:

| Class | YOLO class ID |
|---|---:|
| Red | 0 |
| Green | 1 |
| Black | 2 |

Example: an image in `types-of-switch/train/red/` receives class ID 0. This separates **where the object is** (foreground segmentation) from **what color it is** (the selected folder).

A green switch can blend with the green belt. In R01, the dark body and terminals still help reveal its outline. A switch can also appear black later in the recording as the cap turns away, so visual verification and stable tracking are important.

### Step G — Convert pixel coordinates to YOLO format

YOLO detection labels use one line per object:

```text
class_id x_center y_center width height
```

The four coordinates are normalized to the full image dimensions (0 to 1). They are **not** corner coordinates.

```python
xc = (x1 + x2) / (2 * width)
yc = (y1 + y2) / (2 * height)
bw = (x2 - x1) / width
bh = (y2 - y1) / height
line = f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
```

For an actual original red example in the manifest, `R01/training/frames/01/053.jpg`, the recorded bounding rectangle is `(48, 75, 82, 127)`. At 256 × 256, the normalized label is approximately:

```text
0 0.253906 0.394531 0.132812 0.203125
```

Each image and label file have matching stems. A frame with no visible object must have an empty annotation file, rather than a fabricated bounding box.

## 5. How to inspect the original labels

From the local-work archive (the gallery helper is kept outside the lean release):

```bash
source .venv/bin/activate
python view_annotations.py
```

This opens a gallery with train/validation/test and color filters. It reads the existing `.txt` annotations and overlays boxes, allowing you to inspect or flag incorrect labels.

For the minute-long synthetic dataset:

```bash
python view_annotations.py --dataset dataset/switches
```

A representative preview is also available in `synthetic_minute/annotation_preview.jpg`.

## 6. How to label manually instead

In an image annotation tool (for example CVAT, Label Studio or another YOLO-compatible annotator):

1. Create three classes: red, green, black.
2. Import the images or extracted video frames.
3. Draw a tight rectangle around the entire visible switch, including terminals.
4. Select its known color class.
5. Repeat for every visible switch in each frame. For partially visible switches, annotate only their visible extent consistently; skip objects extremely small or unidentifiable if your documented annotation convention requires that.
6. Leave genuinely empty frames with no boxes.
7. Review the annotations and export YOLO object detection labels. Separate training, validation and test clips rather than randomly mixing nearly identical neighboring frames.

For a long fixed-camera sequence, an annotation tool can interpolate boxes between keyframes, but verify the interpolated boxes where objects appear, stop, turn or leave.

## 7. Annotation versus tracking versus flow anomaly detection

These solve separate tasks:

| Task | Purpose | Factory Watchtower approach |
|---|---|---|
| Auto-annotation | Create training boxes before model training | ROI, foreground mask, connected components, bounding rectangle |
| Object detection | Locate objects and predict their color in a new frame | YOLO26n |
| Object tracking | Keep the same identity for an object across frames | ByteTrack plus camera-specific association and color voting |
| Motion anomaly detection | Identify unusual temporal movement | CNN–LSTM autoencoder; threshold and persistence filter |
| Language analysis | Explain events in readable text | LLM using structured vision evidence |

The auto-annotation stage is not YOLO inference. It creates the labels from which YOLO learns. A bounding box does not by itself distinguish normal from abnormal flow.

## 8. How the synthetic minute was labeled

For the synthetic recording, we did not need to guess where the object appeared. The generator cut switch sprites from original R01 frames using foreground masks, moved those sprites across the same conveyor backdrop, and retained their exact class and position.

At every frame:

1. Determine the sprite's position, scale, and visible region.
2. Clip its alpha mask to the frame boundaries.
3. Calculate the rectangle enclosing visible mask pixels using `np.where`, minimum and maximum coordinates.
4. Assign the original red, green or black class and convert to YOLO normalized coordinates.
5. Write one annotation per visible object, or an empty file if none is visible.
6. Label the flow separately: 0 for the normal scenario, 1 for the scheduled stops. This is synthetic scenario ground truth, not a trained-model prediction.

The generator and annotation viewer are retained in the local archive. The organized labeled frames in this repository are under `dataset/`.

- 60 seconds × 20 FPS = 1,200 frames.
- 2,129 annotated object boxes; 103 empty frames.
- 840 training / 180 validation / 180 test images.
- Flow: 1,120 normal-scenario and 80 interrupted frames.
- The flow autoencoder trains only on normal clips; abnormal labels are reserved for evaluation.

Synthetic images share a limited set of source sprites and a fixed background. These are controlled demonstration data, not independent evidence of production performance. The existing flow feature extractor also assumes one primary component; multi-object flow coverage requires additional design and validation.

## 9. Limitations and improvement options

- ROI and thresholds are specific to the camera, conveyor color, illumination and switch dimensions.
- Shadows, reflections, same-color objects and camera movement can lead to missing or incorrect boxes.
- Connected components may merge overlapping switches or split a single switch.
- For multiple distinct objects, retain multiple components or use an instance-segmentation/detection model.
- Manually review sampled frames across different positions, colors and lighting. When acquiring new data, use independent recordings for train, validation and test splits.
- For a general industrial deployment, prefer a validated detector trained on diverse real production images over hard-coded foreground thresholds.

## 10. Project references

- `switch-detection/manifest.csv` — original labels, source paths and pixel rectangles.
- `switch-detection/README.md` — original annotation method and limitations.
- `view_annotations.py` — YOLO label viewer.
- `train_flow.py` — camera-specific motion feature preprocessing, including `foreground`, `camera_shift` and `extract_clip`.
- `monitor.py` — detector inference, tracking, persistence filter.
- `synthetic_demo/build_minute_dataset.py` — reproducible synthetic video and annotation generation.
