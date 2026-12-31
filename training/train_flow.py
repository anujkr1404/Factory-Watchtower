#!/usr/bin/env python3
"""Train and evaluate normal-only CNN-LSTM conveyor-flow anomaly detection.

CPU-friendly sequence autoencoder: a small CNN encodes foreground/motion maps
from the fixed-camera conveyor ROI; an LSTM encodes a sequence into a bottleneck,
then a recurrent decoder reconstructs the measured motion/shape descriptors.
Train and calibrate only on separate R01 normal training recordings. The
official testing labels are opened only after the model/threshold are fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
R01 = ROOT / "R01"
OUT = ROOT / "models"
SEQ = 6
STRIDE = 4
ROI = (71, 136)
FEATURES = ["velocity_x_px_per_frame", "velocity_y_px_per_frame",
            "center_y", "width", "height", "fill_ratio"]
VAL_CLIPS = {"05", "10", "15", "20", "25", "30"}
# Lower bounds prevent tiny normal variation making a feature dominate.
SCALE_FLOORS = np.array([0.18, 0.15, 2., 3., 3., 0.07], np.float32)
WEIGHTS = torch.tensor([3., 1., 0.7, 1., 1., 0.7], dtype=torch.float32)


def foreground(image):
    """Return largest plausible switch component and its geometric descriptors."""
    image = cv2.resize(image, (256,256), interpolation=cv2.INTER_AREA)
    b,g,r = image.astype(np.int16).transpose(2,0,1)
    mask = ((((g-r)<23)|((b-g)>12)|(g<65))&(g<168)).astype(np.uint8)
    mask[:ROI[0]] = 0
    mask[ROI[1]:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    candidates=[]
    for i in range(1,n):
        x,y,w,h,a = (int(v) for v in stats[i])
        if 9<=w<=62 and 12<=h<=60 and a>=75:
            candidates.append((a*(1. if 24<=h<=52 else .6),i))
    if not candidates:
        return None,None
    _,i=max(candidates); x,y,w,h,a=(int(v) for v in stats[i])
    if x<4 or x+w>252: # partial objects at entry/exit are not reliable motion measurements
        return None,None
    component=(labels==i).astype(np.float32)
    component=cv2.resize(component[ROI[0]:ROI[1]], (64,16),interpolation=cv2.INTER_AREA)
    cx,cy=centers[i]
    geom=np.float32([cx,cy,w,h,a/(w*h)])
    return component,geom


def camera_shift(previous,current):
    """Estimate frame-to-frame translation from stationary background above belt."""
    a=cv2.cvtColor(previous[:58],cv2.COLOR_BGR2GRAY).astype(np.float32)
    b=cv2.cvtColor(current[:58],cv2.COLOR_BGR2GRAY).astype(np.float32)
    win=cv2.createHanningWindow((a.shape[1],a.shape[0]),cv2.CV_32F)
    (x,y),response=cv2.phaseCorrelate(a,b,win)
    if not math.isfinite(x+y) or response<.18 or max(abs(x),abs(y))>20:
        return 0.,0.
    return x,y


def extract_clip(folder:Path, stride=STRIDE):
    frames=sorted(folder.glob("*.jpg"))
    if not frames: raise ValueError(f"No JPEGs in {folder}")
    records=[]; prev=None; prev_geom=None; prev_mask=None
    for i in range(0,len(frames),stride):
        raw=cv2.imread(str(frames[i]))
        if raw is None: raise ValueError(f"Unreadable image {frames[i]}")
        image=cv2.resize(raw,(256,256),interpolation=cv2.INTER_AREA)
        mask,geom=foreground(image)
        if geom is not None and prev_geom is not None:
            sx,sy=camera_shift(prev,image)
            dx=(geom[0]-prev_geom[0]-sx)/stride
            dy=(geom[1]-prev_geom[1]-sy)/stride
            # appearance and motion representation, not ground truth annotation
            channels=np.stack([mask,np.abs(mask-prev_mask)]).astype(np.float32)
            feat=np.float32([dx,dy,geom[1],geom[2],geom[3],geom[4]])
            records.append((i,channels,feat))
        elif geom is None:
            records.append((i,None,None))
        prev=image; prev_geom=geom; prev_mask=mask
    return frames,records


def windows(records, seq=SEQ, stride=STRIDE):
    xx=[]; ff=[]; ends=[]
    for end in range(seq-1,len(records)):
        chunk=records[end-seq+1:end+1]
        if any(r[1] is None for r in chunk): continue
        if any(b[0]-a[0]!=stride for a,b in zip(chunk,chunk[1:])): continue
        xx.append(np.stack([r[1] for r in chunk]))
        ff.append(np.stack([r[2] for r in chunk]))
        ends.append(chunk[-1][0])
    return xx,ff,ends


class FlowAE(nn.Module):
    def __init__(self,features=len(FEATURES)):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv2d(2,8,3,2,1),nn.ReLU(),
            nn.Conv2d(8,12,3,2,1),nn.ReLU(),
            nn.AdaptiveAvgPool2d((2,8)),nn.Flatten(),
            nn.Linear(12*2*8,24),nn.ReLU())
        self.encoder=nn.LSTM(24+features,24,batch_first=True)
        self.bottleneck=nn.Sequential(nn.Linear(24,10),nn.Tanh())
        self.decoder=nn.LSTM(11,24,batch_first=True)
        self.out=nn.Linear(24,features)
    def forward(self,images,descriptors):
        n,t=descriptors.shape[:2]
        encoded=self.cnn(images.reshape(n*t,2,16,64)).reshape(n,t,-1)
        # Bound inputs; denoising makes identity-copying anomalies harder.
        feed=torch.cat((encoded,descriptors.clamp(-3,3)),dim=-1)
        _,(hidden,_)=self.encoder(feed)
        latent=self.bottleneck(hidden[-1]).unsqueeze(1).expand(-1,t,-1)
        time=torch.linspace(-1,1,t,device=feed.device).view(1,t,1).expand(n,-1,-1)
        decoded,_=self.decoder(torch.cat((latent,time),dim=-1))
        return self.out(decoded)


def stack_windows(clips):
    images=[]; features=[]
    for clip in clips:
        _,rec=extract_clip(clip)
        x,f,_=windows(rec)
        if not x: raise ValueError(f"No usable sequences in {clip}")
        images.extend(x); features.extend(f)
        print(f"  {clip.name}: {len(x)} windows",flush=True)
    return np.stack(images),np.stack(features)


def loss_scores(model,images,features,mean,scale,batch_size=32):
    if len(images)==0: return np.empty(0,np.float32)
    features=(np.asarray(features)-mean)/scale
    loader=DataLoader(TensorDataset(torch.from_numpy(np.asarray(images)).float(),
                                    torch.from_numpy(features).float()),batch_size=batch_size)
    vals=[]
    model.eval()
    with torch.no_grad():
        for x,y in loader:
            error=(model(x,y)-y).square()
            weighted=(error*WEIGHTS).sum(-1)/WEIGHTS.sum()
            # Window evidence plus current-frame residual; causal, no future frames.
            vals.append((0.5*weighted.mean(-1)+0.5*weighted[:,-1]).numpy())
    return np.concatenate(vals)


def load_model(path):
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    model=FlowAE()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model,ckpt


def score_clip(model,ckpt,folder):
    stride=int(ckpt["stride"]);seq=int(ckpt["sequence_length"])
    paths,records=extract_clip(Path(folder),stride)
    x,f,ends=windows(records,seq,stride)
    scores=loss_scores(model,x,f,np.asarray(ckpt["mean"],np.float32),
                       np.asarray(ckpt["scale"],np.float32))
    timeline=np.full(len(paths),np.nan,np.float32)
    speed=np.full(len(paths),np.nan,np.float32)
    by_frame={r[0]:r[2] for r in records if r[2] is not None}
    for end,score in zip(ends,scores):
        timeline[end:min(end+stride,len(paths))]=score
        speed[end:min(end+stride,len(paths))]=by_frame[end][0]
    return paths,timeline,speed


def auc(y,s):
    pos=sum(y==1);neg=sum(y==0)
    if pos==0 or neg==0: return None
    order=np.argsort(s,kind="stable")
    ranks=np.empty(len(s),float)
    i=0
    while i<len(s):
        j=i+1
        while j<len(s) and s[order[j]]==s[order[i]]: j+=1
        ranks[order[i:j]]=(i+j+1)/2.
        i=j
    return float((ranks[y==1].sum()-pos*(pos+1)/2)/(pos*neg))


def metrics(y,alert):
    y=np.asarray(y,dtype=bool);alert=np.asarray(alert,dtype=bool)
    tp=int(np.sum(y&alert));fp=int(np.sum(~y&alert))
    fn=int(np.sum(y&~alert));tn=int(np.sum(~y&~alert))
    p=tp/max(1,tp+fp);r=tp/max(1,tp+fn)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=p,recall=r,
                f1=2*p*r/max(1e-10,p+r),accuracy=(tp+tn)/max(1,len(y)))


def train(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads);cv2.setNumThreads(1)
    dirs=sorted(p for p in (args.data/"training"/"frames").iterdir() if p.is_dir())
    validation_clips=set(args.val_clips.split(",")) if args.val_clips else VAL_CLIPS
    train_dirs=[p for p in dirs if p.name not in validation_clips]
    val_dirs=[p for p in dirs if p.name in validation_clips]
    if not train_dirs or not val_dirs: raise ValueError("Expected R01 clips 01..34")
    print("Extracting only normal training recordings...",flush=True)
    tr_x,tr_f=stack_windows(train_dirs)
    print("Extracting held-out normal validation recordings...",flush=True)
    va_x,va_f=stack_windows(val_dirs)
    mean=np.mean(tr_f,axis=(0,1)).astype(np.float32)
    scale=np.maximum(np.std(tr_f,axis=(0,1)),SCALE_FLOORS).astype(np.float32)
    tr_z=(tr_f-mean)/scale
    loader=DataLoader(TensorDataset(torch.from_numpy(tr_x).float(),
                                    torch.from_numpy(tr_z).float()),
                      batch_size=args.batch,shuffle=True)
    model=FlowAE();optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=.5,patience=max(1,args.patience//3),threshold=args.min_delta,threshold_mode="abs",min_lr=min(args.lr,1e-5))
    history=[];best_loss=float("inf");best_state=None;best_epoch=0
    significant_best=float("inf");stale=0;stopped_early=False
    print(f"Training {sum(p.numel() for p in model.parameters()):,} parameters on {len(tr_x)} windows",flush=True)
    for epoch in range(1,args.epochs+1):
        model.train();running=0.
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            noisy=y+torch.randn_like(y)*.15
            output=model(x,noisy)
            loss=((output-y).square()*WEIGHTS).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); running+=float(loss.detach())*len(x)
        vs=loss_scores(model,va_x,va_f,mean,scale)
        vl=float(vs.mean());tl=running/len(tr_x)
        if not np.isfinite(vl): raise RuntimeError("Non-finite validation loss; check data or lower learning rate.")
        lr=optimizer.param_groups[0]["lr"]
        improved = vl < best_loss
        if improved:
            best_loss=vl;best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if vl < significant_best-args.min_delta:
            significant_best=vl;stale=0
        else:
            stale+=1
        scheduler.step(vl)
        history.append({"epoch":epoch,"train_loss":tl,"validation_score":vl,"learning_rate":lr,"best":improved})
        print(f"Epoch {epoch:03d}: training {tl:.5f}, validation {vl:.5f}, lr {lr:.6g}, best epoch {best_epoch}, patience {stale}/{args.patience}",flush=True)
        if stale>=args.patience:
            stopped_early=True
            print(f"Early stopping: no meaningful validation improvement for {stale} epochs.",flush=True)
            break
    if best_state is None: raise RuntimeError("No valid checkpoint.")
    model.load_state_dict(best_state)
    print(f"Restored best epoch {best_epoch} (validation {best_loss:.6f})",flush=True)
    vs=loss_scores(model,va_x,va_f,mean,scale)
    threshold=float(np.quantile(vs,.98))
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    path=out/"flow_autoencoder.pt"
    ckpt=dict(model_state=best_state,mean=mean.tolist(),scale=scale.tolist(),
              threshold=threshold,stride=STRIDE,sequence_length=SEQ,
              feature_names=FEATURES,architecture="CNN-LSTM temporal descriptor autoencoder")
    torch.save(ckpt,path)
    print(f"Saved model: {path} | fixed normal-validation 98th-percentile threshold {threshold:.5f}",flush=True)
    # Only now access the official R01 testing clips and labels.
    all_y=[];all_score=[];per_clip=[];rows=[]
    for clip in sorted((args.data/"testing"/"frames").iterdir()):
        if not clip.is_dir():continue
        label_file=args.data/"test_label"/f"{int(clip.name):03d}.npy"
        label=np.load(label_file,allow_pickle=False).astype(int).reshape(-1)
        paths,scores,speed=score_clip(model,ckpt,clip)
        if len(scores)!=len(label):raise ValueError(f"Label length mismatch {clip}")
        known=np.isfinite(scores)
        flags=known&(scores>=threshold)
        c=dict(clip=clip.name,frames=len(label),scored_frames=int(known.sum()),
               anomalous_frames=int(label.sum()),auc_covered=auc(label[known],scores[known]),
               **metrics(label,flags))
        per_clip.append(c);all_y.append(label);all_score.append(scores)
        for i in range(len(label)):
            rows.append((clip.name,paths[i].name,int(label[i]),
                         float(scores[i]) if known[i] else "",
                         int(flags[i]) if known[i] else "",
                         float(speed[i]) if known[i] else ""))
        print(f"Test {clip.name}: coverage {known.mean():.1%}, F1 (unscored=no alarm) {c['f1']:.3f}",flush=True)
    yy=np.concatenate(all_y);ss=np.concatenate(all_score);known=np.isfinite(ss)
    result=dict(model="CNN-LSTM descriptor autoencoder",train_clips=[p.name for p in train_dirs],
                validation_clips=[p.name for p in val_dirs],
                train_windows=len(tr_x),validation_windows=len(va_x),stride=STRIDE,
                sequence_length=SEQ,epochs=len(history),max_epochs=args.epochs,best_epoch=best_epoch,
                best_validation_score=best_loss,stopped_early=stopped_early,patience=args.patience,
                min_delta=args.min_delta,initial_learning_rate=args.lr,
                normal_validation_threshold=threshold,
                normal_validation_alert_rate=float(np.mean(vs>=threshold)),
                test_scored_coverage=float(known.mean()),test_total_frames=len(yy),
                test_scored_frames=int(known.sum()),
                test_roc_auc_covered=auc(yy[known],ss[known]),
                test_metrics_covered=metrics(yy[known],ss[known]>=threshold),
                test_metrics_unscored_as_no_alarm=metrics(yy,known&(ss>=threshold)),
                per_clip=per_clip,training_history=history,
                limitation="Concept only; segmentation excludes entries/exits or unsupported geometry; known-frame scores are causal and repeated up to stride; uncovered frames are unknown, not proof of normality. Threshold selected only on held-out normal recordings; test labels used for evaluation only.")
    (out/"flow_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    with (out/"flow_test_scores.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["clip","frame","ground_truth","score","alert","velocity_x_px_per_frame"]);w.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ("per_clip","training_history")},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=R01)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--val-clips",default="",help="Comma-separated names of normal validation recordings; default uses original R01 split.")
    p.add_argument("--epochs",type=int,default=100,help="Maximum training epochs")
    p.add_argument("--patience",type=int,default=10,help="Stop after this many epochs without meaningful validation improvement")
    p.add_argument("--min-delta",type=float,default=0.0001,help="Minimum meaningful validation loss improvement")
    p.add_argument("--lr",type=float,default=0.002,help="Initial learning rate; halves automatically on plateau")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--score",type=Path,help="Score one frame folder using trained checkpoint")
    args=p.parse_args()
    if args.epochs<1 or args.patience<1 or args.batch<1 or args.threads<1 or args.min_delta<0 or args.lr<=0:
        p.error("epochs, patience, batch, threads and lr must be positive; min-delta must be nonnegative")
    if args.score:
        torch.set_num_threads(args.threads);cv2.setNumThreads(1)
        model,ckpt=load_model(args.output/"flow_autoencoder.pt")
        paths,scores,speed=score_clip(model,ckpt,args.score)
        out=args.output/f"flow_score_{args.score.name}.csv"
        with out.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["frame","score","alert","velocity_x_px_per_frame"])
            for n,s,v in zip(paths,scores,speed):
                w.writerow([n.name,float(s) if np.isfinite(s) else "",
                            int(s>=ckpt["threshold"]) if np.isfinite(s) else "",
                            float(v) if np.isfinite(v) else ""])
        print(f"Saved {out}, {np.isfinite(scores).sum()}/{len(scores)} frames scored; {int(np.sum(np.isfinite(scores)&(scores>=ckpt['threshold'])))} alert frames.")
    else:
        train(args)

if __name__=="__main__":
    main()
