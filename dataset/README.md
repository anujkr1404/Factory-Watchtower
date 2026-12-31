# Annotated one-minute recording

This is a controlled synthetic composite of IPAD R01 imagery. It contains 1,200 frames and 2,129 visible-object boxes, including 103 empty frames.

- `switches/`: YOLO image/label directories, 840 train, 180 validation, 180 test images. Classes 0 red, 1 green, 2 black.
- `flow/`: normal training clips and normal validation clip 05; test clips and binary NumPy frame labels. Two interruptions total 80 labeled frames.
- `manifest.csv` and `summary.json`: sequence metadata and per-frame annotations.

The split uses contiguous time blocks from shared-source imagery and is not independent real-world evaluation. No raw IPAD collection is included. Source imagery is attributed to IPAD and remains subject to applicable upstream terms; the software license does not relicense third-party data.
