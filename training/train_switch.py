#!/usr/bin/env python3
"""Reusable Factory Watchtower switch detector training and evaluation."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "dataset" / "switches" / "data.yaml",
                   help="YOLO detection dataset YAML (train, val, test, names)")
    p.add_argument("--weights", default=str(ROOT / "models" / "switch_detector.pt"), help="Pretrained weights or checkpoint")
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "switch",
                   help="Training run directory; each run is kept separately")
    p.add_argument("--name", default="demo")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto", help="auto, cpu, mps, or GPU index")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--freeze", type=int, default=0, help="Freeze initial model layers (0 = train all)")
    p.add_argument("--skip-test", action="store_true", help="Skip final test evaluation")
    args = p.parse_args()
    data = args.data.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        p.error("epochs/batch/imgsz must be positive")
    os.chdir(ROOT)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3)
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Fine-tuning {args.weights} on {data} using {device}", flush=True)
    model = YOLO(args.weights)
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=device, workers=0, seed=args.seed,
        patience=args.patience, freeze=args.freeze,
        project=str(output), name=args.name, exist_ok=False,
        cache="ram", amp=False, plots=True,
        # Color is a class label: never shift hue or radically alter saturation.
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.10, mosaic=0.0, mixup=0.0,
        fliplr=0.0, flipud=0.0, degrees=0.0, scale=0.12, translate=0.04,
    )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Checkpoint missing: {best}")
    summary = {"checkpoint":str(best), "dataset":str(data), "device":device,
               "epochs_requested":args.epochs,
               "evaluation_scope":"Concept demo. Black class shares a single source recording across splits; no production or independent-generalization claim.",
               "augmentation":"Hue and saturation disabled to preserve color labels."}
    if not args.skip_test:
        best_model = YOLO(str(best))
        metrics = best_model.val(data=str(data), split="test", imgsz=args.imgsz,
                                 batch=args.batch, device=device, workers=0,
                                 project=str(run_dir), name="heldout_demo_test", plots=True)
        summary["demo_test"] = {k:float(v) for k,v in metrics.results_dict.items()}
        summary["map50_by_class"] = {str(best_model.names[int(i)]):float(v) for i,v in zip(metrics.box.ap_class_index, metrics.box.ap50)}
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
