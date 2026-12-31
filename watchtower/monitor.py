"""Factory Watchtower inference. Uses trained weights, never test labels."""
from __future__ import annotations
import argparse, json, math, collections
from pathlib import Path
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from training.train_flow import load_model, score_clip

ROOT=Path(__file__).resolve().parents[1]
DETECTOR=ROOT/"models/switch_detector.pt"
FLOW=ROOT/"models/flow_tuned/flow_autoencoder.pt"
COLORS={"red":(70,70,255),"green":(60,230,70),"black":(50,220,255)}

def intervals(rows, predicate, kind):
    events=[]; start=None
    for i,row in enumerate(rows+[None]):
        yes=row is not None and predicate(row)
        if yes and start is None: start=i
        if not yes and start is not None:
            batch=rows[start:i]; scores=[r["score"] for r in batch if r["score"] is not None]
            observed=[d for r in batch for d in r["detections"]]
            speeds=[r["velocity"] for r in batch if r["velocity"] is not None]
            events.append({"kind":kind,"start_frame":batch[0]["frame"],"end_frame":batch[-1]["frame"],
                           "frames":len(batch),"peak_score":round(max(scores),4) if scores else None,
                           "observed_colors":sorted(set(d["stable_color"] or d["color"] for d in observed)),
                           "track_ids":sorted(set(d["id"] for d in observed if d["id"] is not None)),
                           "min_velocity_px_per_frame":round(min(speeds),3) if speeds else None,
                           "max_velocity_px_per_frame":round(max(speeds),3) if speeds else None})
            start=None
    return events

def summarize(rows, threshold, allowed, persistence_frames=20):
    tracks={}
    for r in rows:
        for d in r["detections"]:
            if d["id"] is not None:
                tracks.setdefault(d["id"],collections.Counter())
                if d["stable_color"] is not None:tracks[d["id"]][d["stable_color"]]+=1
    counts=collections.Counter(v.most_common(1)[0][0] for v in tracks.values() if v)
    scoreable=sum(r["score"] is not None for r in rows)
    alerts=sum(r["status"]=="ANOMALY" for r in rows)
    pending=sum(r["status"]=="PENDING" for r in rows)
    events=intervals(rows,lambda r:r["status"]=="ANOMALY","Motion anomaly")
    events+=intervals(rows,lambda r:any(d["stable_color"] is not None and d["stable_color"] not in allowed for d in r["detections"]),"Color policy mismatch")
    events.sort(key=lambda e:e["start_frame"])
    return {"frames":len(rows),"scored_frames":scoreable,"unknown_frames":sum(r["status"]=="UNKNOWN" for r in rows),"idle_frames":sum(r["status"]=="IDLE" for r in rows),
            "anomaly_frames":alerts,"pending_frames":pending,"normal_frames":scoreable-alerts-pending,
            "persistence_frames":int(persistence_frames),"persistence_demo_seconds":float(persistence_frames)/20,"demo_clock_fps":20,
            "threshold":round(float(threshold),5),"unique_tracks":len(tracks),"unconfirmed_color_tracks":sum(not v for v in tracks.values()),
            "switch_counts":{c:int(counts[c]) for c in ("red","green","black")},"allowed_colors":list(allowed),
            "events":events,"note":"Recorded R01 replay, predictions only. Single-switch passage IDs reconcile duplicate and fragmented YOLO/ByteTrack detections; color is stabilized from the visible front-facing portion of the pass. A motion alert requires consecutive frames above threshold; pending spikes are not confirmed incidents. Unknown is not verified normal; no physical root cause is established."}

def multi_associate(candidates, index, bank):
    """Deduplicate overlapping boxes and associate distinct switches one-to-one."""
    def iou(a,b):
        x=max(0,min(a[2],b[2])-max(a[0],b[0]))
        y=max(0,min(a[3],b[3])-max(a[1],b[1]))
        inter=x*y
        return inter/max(1e-6,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
    distinct=[]
    for candidate in sorted(candidates,key=lambda c:c[0],reverse=True):
        if all(iou(candidate[1],prior[1])<.35 for prior in distinct):
            distinct.append(candidate)
    active=bank.setdefault("active",{})
    for tid in list(active):
        if index-active[tid]["last"]>25:del active[tid]
    pairs=[]
    for j,(_,box,_,raw_id) in enumerate(distinct):
        cx=float(box[0]+box[2])/2;cy=float(box[1]+box[3])/2
        for tid,t in active.items():
            dt=index-t["last"]
            dx=cx-t["center"];dy=cy-t["cy"]
            if abs(dx)<=min(45,10+3*dt) and abs(dy)<=20:
                distance=math.hypot(dx,dy)
                cost=distance-(8 if raw_id is not None and raw_id==t.get("raw_id") else 0)
                pairs.append((cost,j,tid))
    assigned={};used=set()
    for _,j,tid in sorted(pairs):
        if j not in assigned and tid not in used:
            assigned[j]=tid;used.add(tid)
    output=[]
    for j,(p,box,raw_color,raw_id) in enumerate(distinct):
        cx=float(box[0]+box[2])/2;cy=float(box[1]+box[3])/2
        if j not in assigned:
            bank["next"]+=1;tid=bank["next"]
            active[tid]={"id":tid,"votes":collections.Counter(),"stable":None}
        else:tid=assigned[j]
        t=active[tid]
        t.update(last=index,center=cx,cy=cy,raw_id=raw_id)
        if t["stable"] is None:
            t["votes"][raw_color]+=1
            c,n=t["votes"].most_common(1)[0]
            if sum(t["votes"].values())>=5 and n/sum(t["votes"].values())>=.75:t["stable"]=c
        output.append((p,box,raw_color,raw_id,t))
    return output

def visualize(result, status, score, velocity, index, allowed, track, runtime=None):
    raw=result.orig_img
    frame=cv2.resize(raw,(640,640),interpolation=cv2.INTER_LINEAR)
    sx=640/raw.shape[1];sy=640/raw.shape[0]
    boxes=result.boxes;detections=[];candidates=[]
    if boxes is not None and len(boxes):
        coords=boxes.xyxy.detach().cpu().numpy(); cls=boxes.cls.detach().cpu().numpy()
        conf=boxes.conf.detach().cpu().numpy()
        ids=boxes.id.detach().cpu().numpy() if boxes.id is not None else [None]*len(coords)
        for box,c,p,tid in zip(coords,cls,conf,ids):
            x1,y1,x2,y2=map(float,box)
            if 65 <= (y1+y2)/2 <= 145 and 5 <= x2-x1 <= 75 and 12 <= y2-y1 <= 80:
                candidates.append((float(p),box,str(result.names[int(c)]),None if tid is None else int(tid)))
    selected=[]
    if track.get("multi"):
        selected=multi_associate(candidates,index,track)
    elif candidates:
        # R01 depicts one switch passage at a time. Retain one plausible YOLO detection
        # per frame; overlapping predictions of different classes are not extra switches.
        p,box,raw_color,raw_id=max(candidates,key=lambda c:c[0])
        xcenter=float(box[0]+box[2])/2
        if track["id"] is None or index-track["last"]>25 or (track["center"]>195 and xcenter<55):
            track["next"]+=1;track["id"]=track["next"];track["votes"]=collections.Counter();track["stable"]=None
        track["last"]=index;track["center"]=xcenter
        # Establish color from the first, front-facing part of the pass. Later the
        # colored face is hidden by perspective; do not change a confirmed type.
        if xcenter<=135 and track["stable"] is None:
            track["votes"][raw_color]+=1
            c,n=track["votes"].most_common(1)[0]
            total=sum(track["votes"].values())
            if total>=5 and n/total>=.75:track["stable"]=c
        selected=[(p,box,raw_color,raw_id,track)]
    for p,box,raw_color,raw_id,track in selected:
        stable=track["stable"]
        name=stable or raw_color
        x1,y1,x2,y2=[int(v) for v in (box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy)]
        color=COLORS.get(name,(230,230,230));cv2.rectangle(frame,(x1,y1),(x2,y2),color,3)
        label=f"{name.upper()}{'' if stable else '?'} | Track {track['id']}"
        if stable and stable not in allowed: label+=" | CHECK"
        (w,h),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.55,1)
        x=max(0,min(x1,640-w-12));y=max(19,y1-3)
        cv2.rectangle(frame,(x,y-h-7),(x+w+10,y+4),color,-1)
        cv2.putText(frame,label,(x+4,y),cv2.FONT_HERSHEY_SIMPLEX,.55,(18,18,18),1,cv2.LINE_AA)
        detections.append({"id":track["id"],"raw_tracker_id":raw_id,"color":raw_color,"stable_color":stable,
                           "confidence":round(p,4),"bbox":[round(float(v),1) for v in box]})
    motion=runtime.update(index,detections,raw) if runtime is not None else None
    if motion:status,score,velocity=motion["status"],motion["score"],motion["velocity"]
    visible_status={"PENDING":"NORMAL","NORMAL":"NORMAL","ANOMALY":"ABNORMAL","UNKNOWN":"N/A","IDLE":"IDLE"}[status]
    strip=(55,190,255) if status=="UNKNOWN" else ((55,65,240) if status=="ANOMALY" else (65,200,95))
    cv2.rectangle(frame,(0,0),(639,38),(17,24,38),-1)
    cv2.putText(frame,f"FRAME {index:03d} | FLOW: {visible_status}",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.63,strip,2,cv2.LINE_AA)
    scoretext="N/A" if score is None else f"{score:.3f}"
    speedtext="N/A" if velocity is None else f"{velocity:.2f} px/frame"
    cv2.rectangle(frame,(0,600),(639,639),(17,24,38),-1)
    cv2.putText(frame,f"Anomaly score: {scoretext}   |   Motion: {speedtext}",(12,625),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
    ok,jpg=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,84])
    if not ok:raise RuntimeError("Could not encode frame")
    return (jpg.tobytes(),detections,motion) if runtime is not None else (jpg.tobytes(),detections)


def analyze(folder,detector=DETECTOR,flow=FLOW,allowed=("red","green"),callback=None,device="cpu",limit=None,persistence_frames=20):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    folder=Path(folder)
    flow_model,ckpt=load_model(flow); paths,scores,speeds=score_clip(flow_model,ckpt,folder)
    threshold=float(ckpt["threshold"])
    if persistence_frames<1: raise ValueError("Persistence must be at least one source frame.")
    streak=0
    if limit is not None:paths=paths[:limit]
    det=YOLO(str(detector));rows=[];frames=[];track={"id":None,"next":0,"last":-100,"center":0.,"stable":None,"votes":collections.Counter(),"multi":folder.parent.name=="synthetic_demo"}
    # An explicit list preserves clip order. Persist trackers only within this new model instance.
    for i,p in enumerate(paths):
        result=det.track(source=str(p),persist=True,tracker="bytetrack.yaml",verbose=False,
                         device=device,imgsz=320,conf=.25)[0]
        score=float(scores[i]) if np.isfinite(scores[i]) else None
        speed=float(speeds[i]) if np.isfinite(speeds[i]) else None
        above=score is not None and score>=threshold
        streak=streak+1 if above else 0
        status="UNKNOWN" if score is None else ("ANOMALY" if streak>=persistence_frames else ("PENDING" if above else "NORMAL"))
        image,detections=visualize(result,status,score,speed,i,allowed,track)
        row={"frame":i,"image_name":p.name,"status":status,"score":score,"velocity":speed,"streak":streak,"detections":detections}
        rows.append(row);frames.append(image)
        if callback:callback(i,len(paths),image,row)
    summary=summarize(rows,threshold,allowed,persistence_frames)
    if track.get("multi"):summary["note"]="Synthetic composited demo. Distinct YOLO boxes use independent passage tracking and color votes. Flow model is still single-switch trained; multi-switch motion is exploratory, not validated production evidence."
    return {"rows":rows,"frames":frames,"summary":summary,"clip":folder.name}

def analyze_minute(folder, allowed=("red","green"),callback=None,device="cpu",limit=None,persistence_frames=20):
    from training.train_track_flow import LiveTrackFlow, DET
    torch.set_num_threads(2);cv2.setNumThreads(1)
    folder=Path(folder);paths=sorted(folder.glob("*.jpg"))
    if limit is not None:paths=paths[:limit]
    runtime=LiveTrackFlow(persistence_frames);det=YOLO(str(DET))
    rows=[];frames=[];bank={"multi":True,"next":0}
    # Predict each source frame; custom one-to-one association keeps IDs across frames.
    for i,p in enumerate(paths):
        result=det.predict(str(p),verbose=False,device=device,imgsz=320,conf=.25)[0]
        image,detections,motion=visualize(result,"UNKNOWN",None,None,i,allowed,bank,runtime)
        row={"frame":i,"image_name":p.name,"detections":detections,**motion}
        rows.append(row);frames.append(image)
        if callback:callback(i,len(paths),image,row)
    summary=summarize(rows,1.0,allowed,persistence_frames)
    summary["note"]="Recorded video analysis. YOLO multi-object detection and independent temporal track-flow score combine learned motion prediction with a calibrated low-speed/reverse cue. Idle requires no switch detections and a visibly empty fixed belt; unobserved is not normal. Camera-specific proof-of-concept models; not validated for production."
    summary["motion_model"]="Per-switch CNN-LSTM temporal prediction + explicit motion guard"
    summary["observed_coverage"]=(len(rows)-summary["unknown_frames"])/max(1,len(rows))
    return {"rows":rows,"frames":frames,"summary":summary,"clip":folder.name}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--clip",default="03");p.add_argument("--limit",type=int)
    p.add_argument("--device",default="cpu");a=p.parse_args()
    result=analyze(ROOT/"R01/testing/frames"/a.clip,device=a.device,limit=a.limit)
    print(json.dumps(result["summary"],indent=2))
