"""Prepare separate augmented training datasets without modifying original inputs."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"augmented_training"
FLOW=BASE/"flow"
for sub in ("training/frames","testing/frames","test_label"):(FLOW/sub).mkdir(parents=True,exist_ok=True)
def link(src,dst):
    if dst.exists():
        assert dst.resolve()==src.resolve(),dst
    else:dst.symlink_to(src.resolve(),target_is_directory=src.is_dir())
real=ROOT/"R01"
synth=ROOT/"synthetic_minute/flow-dataset"
for src in (real/"training/frames").iterdir():
    if src.is_dir():link(src,FLOW/"training/frames"/src.name)
for old,new in [("01","35"),("02","36"),("03","37"),("05","40")]:
    link(synth/"training/frames"/old,FLOW/"training/frames"/new)
for src in (real/"testing/frames").iterdir():
    if src.is_dir():link(src,FLOW/"testing/frames"/src.name)
for src in (real/"test_label").glob("*.npy"):link(src,FLOW/"test_label"/src.name)
for old,new in [("01","51"),("02","52")]:
    link(synth/"testing/frames"/old,FLOW/"testing/frames"/new)
    link(synth/"test_label"/f"{int(old):03d}.npy",FLOW/"test_label"/f"{int(new):03d}.npy")
det=BASE/"switch-detection";det.mkdir(exist_ok=True)
orig=ROOT/"switch-detection"
synthetic=ROOT/"synthetic_minute/switch-detection"
# Ultralytics accepts lists of image directories and locates the matching label directories.
config=["path: "+str(ROOT)]
for split in ("train","val","test"):
    config.extend([f"{split}:",f"  - {orig/'images'/split}",f"  - {synthetic/'images'/split}"])
config.extend(["names:","  0: red","  1: green","  2: black"])
(det/"data.yaml").write_text("\n".join(config)+"\n")
(BASE/"README.md").write_text("""# Augmented concept training

Real R01 normal training clips plus synthetic normal clips 35–37; original normal validation 05,10,15,20,25,30 plus synthetic 40; test real 01–15 and synthetic 51–52 reported per clip. YOLO combines the matching original and synthetic split directories. Synthetic frames are not independent and use original source imagery, including a black switch from real test clip 07. Mixed test metrics are demonstration only, not independent accuracy. The flow architecture still uses the largest component; more training cannot eliminate gaps due to its observation rules.
""")
print("Augmented training datasets ready.")
