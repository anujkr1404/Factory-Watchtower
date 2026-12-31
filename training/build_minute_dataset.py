"""Build a separate 60s composited concept dataset; do not retrain models."""
from pathlib import Path
import cv2, numpy as np, csv, json, shutil
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"synthetic_minute"
OUT.mkdir(exist_ok=True)
FPS=20;W=H=256
files=sorted((ROOT/"R01/testing/frames/09").glob("*.jpg"))
background=np.median(np.stack([cv2.imread(str(p)) for p in files[::4]]),axis=0).astype(np.uint8)
ref=cv2.imread(str(files[0]));background[:72]=ref[:72];background[158:]=ref[158:]
with (ROOT/"switch-detection/manifest.csv").open() as f:manifest=list(csv.DictReader(f))
SOURCES=[
{"red":"R01/training/frames/01/053.jpg","green":"R01/training/frames/11/060.jpg","black":"R01/testing/frames/07/050.jpg"},
{"red":"R01/training/frames/01/068.jpg","green":"R01/training/frames/11/078.jpg","black":"R01/testing/frames/07/103.jpg"}]
def sprite(path):
    row=next(r for r in manifest if r["source"]==path)
    x1,y1,x2,y2=map(int,row["bbox_xyxy"].split())
    img=cv2.imread(str(ROOT/path))
    hue,sat,val=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
    roi=np.zeros((H,W),bool);roi[y1:y2,x1:x2]=True
    signal=((hue>95)|(hue<76)|(val<78)|((sat>200)&(val>125)))&roi
    alpha=signal.astype(np.uint8)*255
    alpha=cv2.morphologyEx(alpha,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    alpha=cv2.morphologyEx(alpha,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(alpha)
    assert n>1,path
    best=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    alpha=(lab==best).astype(np.uint8)*255
    x,y,w,h=map(int,stats[best,:4])
    assert 15<w<55 and 25<h<65,(path,w,h)
    x=max(0,x-2);y=max(0,y-2);w=min(W-x,w+4);h=min(H-y,h+4)
    a=cv2.GaussianBlur(alpha[y:y+h,x:x+w],(3,3),0).astype(np.float32)/255
    return img[y:y+h,x:x+w].copy(),a,y+h//2
sprites=[{c:sprite(p) for c,p in src.items()} for src in SOURCES]
# First half exactly uses the previous simulated paths; later paths vary order,
# spacing, crop/orientation and include deliberate empty-belt periods.
passes=[("red",0.0,0),("green",8.5,0),("red",10.8,0),("red",18.5,0),("green",20.5,0),("black",22.5,0),
        ("black",37.3,1),("red",39.1,1),("green",41.7,1),("red",54.5,1),("black",56.3,1),("green",58.3,1)]
stops=[(25.,27.),(45.2,47.2)]
ids={"red":0,"green":1,"black":2}
def compose(t):
    frame=background.copy();labels=[]
    for ident,(color,start,variant) in enumerate(passes,1):
        elapsed=t-start
        for a,b in stops:
            elapsed-=max(0.,min(t,b)-max(start,a))
        cx=-20+30.0*elapsed
        if cx<-25 or cx>281:continue
        patch,alpha,cy=sprites[variant][color]
        scale=1.0+0.04*(cx-128)/128
        w,h=max(1,round(patch.shape[1]*scale)),max(1,round(patch.shape[0]*scale))
        patch=cv2.resize(patch,(w,h),interpolation=cv2.INTER_LINEAR)
        a=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_LINEAR)
        x=round(cx-w/2);y=round(cy-h/2+2.5*(cx-50)/200)
        xl,yl,xr,yr=max(0,x),max(0,y),min(W,x+w),min(H,y+h)
        if xl>=xr or yl>=yr:continue
        p=patch[yl-y:yr-y,xl-x:xr-x];m=a[yl-y:yr-y,xl-x:xr-x]
        old=frame[yl:yr,xl:xr]
        frame[yl:yr,xl:xr]=np.clip(old*(1-m[...,None])+p*m[...,None],0,255).astype(np.uint8)
        ys,xs=np.where(m>=.35)
        if len(xs)>=4 and xs.max()>xs.min() and ys.max()>ys.min():
            box=(xl+int(xs.min()),yl+int(ys.min()),xl+int(xs.max())+1,yl+int(ys.max())+1)
            labels.append((ids[color],ident,box))
    return frame,labels

def writer(path):
    w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H));assert w.isOpened()
    return w
all_frames=OUT/"frames";all_frames.mkdir(exist_ok=True)
yolo=OUT/"switch-detection"
for split in ("train","val","test"):
    for kind in ("images","labels"):(yolo/kind/split).mkdir(parents=True,exist_ok=True)
flow=OUT/"flow-dataset"
flow_blocks=[("training","01",0,170),("training","02",170,460),("testing","01",460,560),("training","03",560,752),("training","05",752,895),("testing","02",895,1200)]
(flow/"test_label").mkdir(parents=True,exist_ok=True)
for group,clip,a,b in flow_blocks:(flow/group/"frames"/clip).mkdir(parents=True,exist_ok=True)
full=writer(OUT/"60-second-demo.mp4");second=writer(OUT/"conveyor_second_30s.mp4")
first=cv2.VideoCapture(str(ROOT/"synthetic_demo/conveyor_30s_synthetic.mp4"));assert first.isOpened()
all_labels=[];stats=Counter();class_stats=Counter();flow_labels=[];preview=[]
for n in range(1200):
    t=n/FPS;frame,boxes=compose(t)
    if n<600:
        ok,original=first.read();assert ok
        # The first half is the original encoded video. Its positions were
        # recreated exactly to obtain deterministic annotation polygons.
        frame=original
    else:second.write(frame)
    full.write(frame)
    fn=f"{n:04d}.jpg";fp=all_frames/fn
    assert cv2.imwrite(str(fp),frame,[cv2.IMWRITE_JPEG_QUALITY,95])
    split="train" if n<840 else "val" if n<1020 else "test"
    shutil.copyfile(fp,yolo/"images"/split/fn)
    lines=[]
    for cls,ident,(x1,y1,x2,y2) in boxes:
        lines.append(f"{cls} {(x1+x2)/(2*W):.6f} {(y1+y2)/(2*H):.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        class_stats[(split,cls)]+=1
    (yolo/"labels"/split/f"{n:04d}.txt").write_text("\n".join(lines)+("\n" if lines else ""))
    abnormal=int(any(a<=t<b for a,b in stops))
    flow_labels.append(abnormal)
    stats[(split,"images")]+=1;stats[("all","empty")]+=int(not boxes)
    stats[("all",f"{len(boxes)} objects")]+=1
    block=next((g,c,a,b) for g,c,a,b in flow_blocks if a<=n<b)
    group,clip,a,b=block
    shutil.copyfile(fp,flow/group/"frames"/clip/f"{n-a:03d}.jpg")
    all_labels.append({"frame":n,"seconds":t,"flow_label":abnormal,"visible_switches":len(boxes),"yolo_split":split,"flow_group":group,"flow_clip":clip,"boxes":json.dumps([{"class":cls,"id":ident,"xyxy":box} for cls,ident,box in boxes])})
    if n in (80,250,490,519,580,700,805,875,920,1000,1080,1170):
        im=frame.copy()
        for cls,ident,(x1,y1,x2,y2) in boxes:
            color=[(70,70,255),(60,230,70),(50,220,255)][cls]
            cv2.rectangle(im,(x1,y1),(x2-1,y2-1),color,1);cv2.putText(im,["red","green","black"][cls],(x1,max(10,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,.33,color,1)
        cv2.putText(im,f"{t:g}s | {'STOP' if abnormal else 'NORMAL'}",(5,247),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
        preview.append(im)
first.release();full.release();second.release()
for g,c,a,b in flow_blocks:
    if g=="testing":np.save(flow/"test_label"/f"{int(c):03d}.npy",np.array(flow_labels[a:b],dtype=np.uint8))
    else:assert sum(flow_labels[a:b])==0
np.save(flow/"all_frame_labels.npy",np.array(flow_labels,dtype=np.uint8))
with (OUT/"manifest.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(all_labels[0]));w.writeheader();w.writerows(all_labels)
(yolo/"data.yaml").write_text(f"path: {yolo}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: red\n  1: green\n  2: black\n")
cv2.imwrite(str(OUT/"annotation_preview.jpg"),np.vstack([np.hstack(preview[i:i+4]) for i in range(0,12,4)]))
for path,n in [(OUT/"60-second-demo.mp4",1200),(OUT/"conveyor_second_30s.mp4",600)]:
    cap=cv2.VideoCapture(str(path));assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n and abs(cap.get(cv2.CAP_PROP_FPS)-FPS)<.01
    decoded=0
    while cap.read()[0]:decoded+=1
    cap.release();assert decoded==n
summary={"duration_seconds":60,"fps":FPS,"frames":1200,"flow_abnormal_frames":sum(flow_labels),"flow_normal_frames":1200-sum(flow_labels),"object_counts_by_frame":{k[1]:v for k,v in stats.items() if k[0]=="all"},"yolo_split":{s:stats[(s,"images")] for s in ("train","val","test")},"yolo_boxes":{s:{c:class_stats[(s,i)] for c,i in ids.items()} for s in ("train","val","test")},"stops_seconds":stops,"flow_blocks":[{"group":g,"clip":c,"start_frame":a,"end_exclusive":b,"label_count":sum(flow_labels[a:b])} for g,c,a,b in flow_blocks]}
(OUT/"summary.json").write_text(json.dumps(summary,indent=2))
(OUT/"README.md").write_text("""# Synthetic minute – concept dataset only

A 60-second, 20 FPS composite made from IPAD R01 switch crops and camera background. First 30 seconds preserve the previous clip; the second continues the same scene with varying entries, colors, overlap, empty belt and a second stop. No actual camera recording is implied.

- `60-second-demo.mp4`: combined video; `conveyor_second_30s.mp4`: second portion.
- `frames/`: all 1,200 frames; `manifest.csv`: exact synthetic frame labels and visible-object bounding boxes.
- `switch-detection/`: YOLO images and labels, including empty label files for background frames. 70/15/15 contiguous temporal split, not independent recordings.
- `flow-dataset/`: R01-compatible normal-only training clips, clip 05 reserved for normal validation by the current flow script, test clips with frame-level NumPy binary labels. Empty belt is non-interruption by scenario definition, not proof of model observability.
- `annotation_preview.jpg`: representative labeled frames.

Both datasets are synthetic and originate from a shared camera and very limited source sprites. No independent test accuracy can be claimed. Keep separate from the original IPAD benchmark and do not train until reviewed. Current flow preprocessing expects one largest component, so retraining alone is not a full multi-switch solution.
""")
print(json.dumps(summary,indent=2))
