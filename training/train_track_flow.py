"""Per-switch temporal flow model for the synthetic concept replay.
Train on normal trajectories, using actual detector boxes, not scenario labels.
"""
from pathlib import Path
import argparse, collections, json, math
import numpy as np
import cv2, torch
from torch import nn
from ultralytics import YOLO
from watchtower.monitor import multi_associate, ROOT
from watchtower.monitor import camera_shift

DET=ROOT/"models/switch_detector.pt"
OUT=ROOT/"runs/track_flow"
DATA=ROOT/"dataset/flow"
SEQ=5
STRIDE=2

class TemporalFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(6,16,3,padding=1),nn.ReLU(),nn.Conv1d(16,16,3,padding=1),nn.ReLU())
        self.lstm=nn.LSTM(16,24,batch_first=True)
        self.head=nn.Linear(24,2)
    def forward(self,x):
        y=self.conv(x.transpose(1,2)).transpose(1,2)
        y,_=self.lstm(y)
        return self.head(y[:,-1])

def box_candidates(result):
    b=result.boxes
    if b is None or not len(b):return []
    ids=b.id.cpu().numpy() if b.id is not None else [None]*len(b)
    return [(float(p),box,str(result.names[int(c)]),None if tid is None else int(tid)) for p,box,c,tid in zip(b.conf.cpu().numpy(),b.xyxy.cpu().numpy(),b.cls.cpu().numpy(),ids) if 65<=(box[1]+box[3])/2<=145 and 5<=box[2]-box[0]<=75 and 12<=box[3]-box[1]<=80]

class TrackFeatures:
    def __init__(self):
        self.hist={};self.prev=None;self.shift=np.zeros(2);self.bank={"active":{},"next":0}
    def sample(self,index,detections,raw):
        # Maintain a background-relative position rather than confusing camera shake with motion.
        if self.prev is not None:self.shift+=np.array(camera_shift(self.prev,raw))
        self.prev=raw.copy()
        ready=[];visible=[]
        for d in detections:
            tid=d["id"];x1,y1,x2,y2=d["bbox"]
            if x1<2 or x2>254:continue  # cropped object cannot yield accurate velocity
            visible.append(tid)
            pos=np.array([(x1+x2)/2,(y1+y2)/2],dtype=float)-self.shift
            h=self.hist.setdefault(tid,collections.deque(maxlen=SEQ+5))
            if h and index-h[-1][0]>STRIDE*2:h.clear()
            h.append((index,pos,float(x2-x1),float(y2-y1)))
            if len(h)<SEQ+2:continue
            a=list(h);feats=[]
            # Overlapping displacement estimates reduce single-frame box jitter.
            for j in range(len(a)-SEQ-1,len(a)-1):
                n,p,w,hh=a[j];n0,p0,_,_=a[j-1]
                v=(p-p0)/(n-n0)
                feats.append([p[0]/256,p[1]/256,w/64,hh/64, v[0]/2,v[1]/2])
            n,p,_,_=a[-1];n0,p0,_,_=a[-4]
            velocity=(p-p0)/(n-n0)
            ready.append((tid,np.asarray(feats,dtype=np.float32),velocity.astype(np.float32)))
        return ready,visible

def detect_records(folder,detector,device):
    paths=sorted(Path(folder).glob("*.jpg"));tracker=TrackFeatures();out=[]
    selected=paths[::STRIDE]
    for i,r in enumerate(detector.predict([str(p) for p in selected],stream=True,imgsz=320,conf=.25,device=device,batch=32,verbose=False)):
        index=i*STRIDE
        boxes=multi_associate(box_candidates(r),index,tracker.bank)
        ds=[{"id":tr["id"],"bbox":list(map(float,box)),"color":c} for _,box,c,_,tr in boxes]
        tracks,visible=tracker.sample(index,ds,r.orig_img)
        out.append((index,tracks,len(ds),len(visible)))
    return paths,out

def arrays(records):
    samples=[(x,v) for _,tracks,_,_ in records for _,x,v in tracks]
    return np.stack([x for x,_ in samples]),np.stack([v for _,v in samples])

def predict(model,x):
    with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):return model(torch.from_numpy(np.ascontiguousarray(x)).float()).numpy()

def raw_scores(model,x,v,center,scale):
    expected=predict(model,x)
    residual=np.max(np.abs(v-expected)/scale,axis=1)
    baseline=np.abs(v[:,0]-center[0])/scale[0]
    return np.maximum(residual,baseline)

def load_track_model(path=ROOT/"models/track_flow.pt"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    model=TemporalFlow();model.load_state_dict(ck["state"]);model.eval()
    return model,ck

def combined_scores(model,x,v,ck):
    center=np.array(ck["center"]);scale=np.array(ck["scale"])
    learned=raw_scores(model,x,v,center,scale)/ck["validation_threshold"]
    # Independent low-speed cue is intentionally explicit, not an AI claim:
    # a reliable visible switch moving less than a quarter of normal speed.
    stopped=0.25*max(float(center[0]),.4)/np.maximum(np.abs(v[:,0]),.05)
    reverse=np.maximum(0,-v[:,0])/.25
    return np.maximum.reduce([learned,stopped,reverse])

def summarize_test(model,ck,records,n,y):
    scores=np.full(n,np.nan);idle=np.zeros(n,bool)
    for i,tracks,count,visible in records:
        until=min(n,i+STRIDE)
        if tracks:
            x=np.stack([q[1] for q in tracks]);v=np.stack([q[2] for q in tracks])
            scores[i:until]=float(combined_scores(model,x,v,ck).max())
        elif not count:idle[i:until]=True
    flags=np.zeros(n,bool);streak=0
    for i,s in enumerate(scores):
        streak=streak+1 if np.isfinite(s) and s>=1 else 0
        flags[i]=streak>=10
    known=np.isfinite(scores)|idle
    tp=int(np.sum(flags&y));fp=int(np.sum(flags&~y));fn=int(np.sum(~flags&y))
    return {"frames":n,"scored":int(np.isfinite(scores).sum()),"idle_candidates":int(idle.sum()),"unobserved":int((~known).sum()),"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),"f1":2*tp/max(1,2*tp+fp+fn)}

def train(epochs=80,patience=12,weights=None):
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(2);cv2.setNumThreads(1)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    detector=YOLO(str(DET));train_records=[];val_records=[]
    for folder in sorted((DATA/"training/frames").iterdir()):
        _,rec=detect_records(folder,detector,device)
        group=val_records if folder.name=="05" else train_records
        group.extend(rec)
        print("Normal clip",folder.name,"track samples",sum(len(z[1]) for z in rec),flush=True)
    tr_x,tr_v=arrays(train_records);va_x,va_v=arrays(val_records)
    print("Training temporal model",len(tr_x),"normal windows; validating on",len(va_x),flush=True)
    model=TemporalFlow()
    if weights is not None:
        ck=torch.load(weights,map_location="cpu",weights_only=True);model.load_state_dict(ck["state"])
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    tx=torch.from_numpy(tr_x);ty=torch.from_numpy(tr_v)
    best=float("inf");state=None;best_epoch=0;stale=0;history=[]
    for epoch in range(1,epochs+1):
        model.train()
        for batch in torch.randperm(len(tx)).split(64):
            opt.zero_grad();loss=nn.functional.smooth_l1_loss(model(tx[batch]),ty[batch]);loss.backward();opt.step()
        model.eval();v=float(np.mean(np.abs(predict(model,va_x)-va_v)))
        history.append(v)
        if v<best-1e-4:best=v;best_epoch=epoch;state={k:t.detach().clone() for k,t in model.state_dict().items()};stale=0
        else:stale+=1
        if epoch%5==0 or epoch==1:print("epoch",epoch,"validation MAE",round(v,4),"best",best_epoch,flush=True)
        if stale>=patience:break
    model.load_state_dict(state);model.eval()
    center=np.median(tr_v,axis=0)
    scale=np.maximum(np.median(np.abs(tr_v-center),axis=0)*1.4826,[.18,.12])
    threshold=max(1.,float(np.quantile(raw_scores(model,va_x,va_v,center,scale),.98)))
    ck={"state":state,"center":center.tolist(),"scale":scale.tolist(),"validation_threshold":threshold,"sequence":SEQ,"stride":STRIDE,"threshold":1.0,"best_epoch":best_epoch}
    OUT.mkdir(parents=True,exist_ok=True);torch.save(ck,OUT/"track_flow.pt")
    report={"best_epoch":best_epoch,"epochs":epoch,"normal_train_windows":len(tr_x),"normal_validation_windows":len(va_x),"normal_speed_px_per_frame":center.tolist(),"learned_validation_threshold":threshold,"validation_mae":best,"synthetic_test":[]}
    for folder in sorted((DATA/"testing/frames").iterdir()):
        paths,rec=detect_records(folder,detector,device)
        labels=np.load(DATA/"test_label"/f"{int(folder.name):03d}.npy").astype(bool)
        m=summarize_test(model,ck,rec,len(paths),labels);m["clip"]=folder.name;report["synthetic_test"].append(m);print("Test",m,flush=True)
    report["limitation"]="Synthetic video shares source imagery; not independent production evaluation. Idle candidates need a visibility check in live replay."
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("TRACK FLOW COMPLETE",json.dumps(report),flush=True)
def evaluate_saved():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model,ck=load_track_model(OUT/"track_flow.pt")
    detector=YOLO(str(DET))
    device="mps" if torch.backends.mps.is_available() else "cpu"
    report={"best_epoch":ck["best_epoch"],"normal_speed_px_per_frame":ck["center"],"learned_validation_threshold":ck["validation_threshold"],"synthetic_test":[]}
    for folder in sorted((DATA/"testing/frames").iterdir()):
        paths,rec=detect_records(folder,detector,device)
        labels=np.load(DATA/"test_label"/f"{int(folder.name):03d}.npy").astype(bool)
        m=summarize_test(model,ck,rec,len(paths),labels);m["clip"]=folder.name;report["synthetic_test"].append(m);print("Test",m,flush=True)
    report["limitation"]="Synthetic shared-source concept evaluation; not independent production accuracy."
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("TRACK FLOW COMPLETE",json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluate",action="store_true")
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--detector",type=Path,default=DET)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--weights",type=Path,help="Optional existing temporal checkpoint for fine-tuning")
    p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--patience",type=int,default=12)
    a=p.parse_args()
    if a.epochs<1 or a.patience<1:p.error("Epochs and patience must be positive.")
    DATA=a.data.resolve();DET=a.detector.resolve();OUT=a.output.resolve()
    if not a.evaluate and (OUT/"track_flow.pt").exists():p.error("Choose a new output folder to preserve the existing checkpoint.")
    evaluate_saved() if a.evaluate else train(a.epochs,a.patience,a.weights)


class LiveTrackFlow:
    """Observe per-object tracks; preserve honest UNKNOWN and distinguish IDLE."""
    def __init__(self, persistence_frames=20):
        self.model,self.ck=load_track_model()
        self.features=TrackFeatures()
        self.hold=persistence_frames
        self.recent={};self.streaks=collections.Counter()
        self.empty_reference=cv2.imread(str(ROOT/"models/empty_belt_reference.jpg"))
    def update(self,index,ds,raw):
        current={d["id"] for d in ds}
        if index%STRIDE==0:
            tracks,_=self.features.sample(index,ds,raw)
            self.recent={}
            if tracks:
                x=np.stack([t[1] for t in tracks]);v=np.stack([t[2] for t in tracks])
                scores=combined_scores(self.model,x,v,self.ck)
                self.recent={t[0]:(float(s),float(vel[0])) for t,s,vel in zip(tracks,scores,v)}
        observed={tid:sv for tid,sv in self.recent.items() if tid in current}
        for tid in list(self.streaks):
            if tid not in observed:del self.streaks[tid]
        for tid,(score,_) in observed.items():
            self.streaks[tid]=self.streaks[tid]+1 if score>=1 else 0
        if observed:
            tid,(score,velocity)=max(observed.items(),key=lambda x:x[1][0])
            sustained=any(self.streaks[i]>=self.hold for i in observed)
            status="ANOMALY" if sustained else ("PENDING" if score>=1 else "NORMAL")
            return {"status":status,"score":score,"velocity":velocity,"streak":max(self.streaks.values()),
                    "track_motion":[{"id":i,"score":s,"velocity":v,"confirmed":self.streaks[i]>=self.hold} for i,(s,v) in observed.items()]}
        # An empty detector output alone is not proof of an empty belt.
        # Compare the fixed synthetic scene against a visibly empty reference.
        idle=False
        if not ds and self.empty_reference is not None:
            diff=cv2.absdiff(raw[65:145],self.empty_reference[65:145]).max(axis=2)
            idle=bool(np.count_nonzero(diff>30)<45)
        return {"status":"IDLE" if idle else "UNKNOWN","score":None,"velocity":None,"streak":0,"track_motion":[]}
