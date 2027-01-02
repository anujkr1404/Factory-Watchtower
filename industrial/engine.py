"""Independent inference worker with bounded state, timestamped events and reconnect."""
from __future__ import annotations
from collections import Counter, deque
from pathlib import Path
from urllib.parse import urlsplit
import math, queue, threading, time, base64, copy
import cv2
from .store import Store

FPS=20
LABELS=('red','green','black')

def restricted_items(detections,allowed):
    # Same stabilized color rule used for the CHECK overlay and incident records.
    return [d for d in detections if d.get('stable_color') and d['stable_color'] not in allowed]

def color_policy_notice(snapshot):
    live=snapshot['health'] in ('Analyzing','Streaming') and snapshot['frames']>0
    items=snapshot.get('restricted_items',[]) if live else []
    def describe(items):
        groups={}
        for item in items:
            groups.setdefault(item['color'],[]).append(str(item['id']))
        return ' · '.join(f"{color.upper()} not allowed (track {', '.join(ids)})" for color,ids in groups.items())
    if items:
        return 'alert','Restricted item detected',describe(items)
    last=snapshot.get('last_restricted')
    if last:
        title='No restricted item currently detected' if live else 'Monitoring inactive'
        return 'clear' if live else 'idle',title,f"Last detected at {last['seconds']:.2f}s: {describe(last['items'])}"
    return ('clear','No restricted item currently detected','Color policy is monitored independently of motion.') if live else ('idle','Color policy — awaiting monitoring','Restricted switch colors will be flagged here.')

class EventRecorder:
    def __init__(self,store,sid):
        self.store=store;self.sid=sid;self.active={}
    def update(self,seconds,row,jpg,allowed):
        ds=row['detections'];motion=row.get('track_motion',[])
        confirmed={t['id'] for t in motion if t.get('confirmed')}
        cases={
          'Motion anomaly': [d for d in ds if d['id'] in confirmed] if row['status']=='ANOMALY' else [],
          'Color policy mismatch':restricted_items(ds,allowed)}
        for kind,objects in cases.items():
            if objects:
                tracks={d['id'] for d in objects}
                colors={d.get('stable_color') or d['color'] for d in objects}
                score=row.get('score') if kind=='Motion anomaly' else None
                if kind not in self.active:
                    iid=self.store.incident(self.sid,kind,seconds,score,tracks,colors,jpg)
                    self.active[kind]={'id':iid,'tracks':tracks,'colors':colors,'peak':score,'last':seconds,'saved':seconds}
                else:
                    e=self.active[kind];e['tracks']|=tracks;e['colors']|=colors;e['last']=seconds
                    if score is not None:e['peak']=max(score,e['peak'] or 0)
                    if seconds-e['saved']>=.5:
                        self.store.update_incident(e['id'],seconds,e['peak'],e['tracks'],e['colors']);e['saved']=seconds
            elif kind in self.active:
                self.close(kind, ended=True)
    def close(self,kind=None,ended=False):
        for k in ([kind] if kind else list(self.active)):
            if k in self.active:
                e=self.active.pop(k)
                self.store.update_incident(e['id'],e['last'],e['peak'],e['tracks'],e['colors'],ended)

def valid_rtsp(url):
    p=urlsplit(url)
    if p.scheme not in ('rtsp','rtsps') or not p.hostname or not p.path:
        raise ValueError('Enter a valid RTSP or RTSPS camera URL.')
    return p

class Engine:
    def __init__(self,store):
        self.store=store;self.lock=threading.RLock();self.thread=None;self.stop_event=threading.Event()
        self.data=self.blank();self.chart=deque(maxlen=240);self.jpeg=None;self.seq=0
    @staticmethod
    def blank():
        return {'session':None,'source':'No source','mode':'','health':'Ready','flow':'N/A','frames':0,
                'scored':0,'unknown':0,'idle':0,'abnormal':0,'elapsed':0.,'observed_seconds':0.,
                'downtime_seconds':0.,'idle_seconds':0.,'counts':dict.fromkeys(LABELS,0),'tracks':0,
                'dropped':0,'reconnects':0,'fps':0.,'score':None,'velocity':None,'incidents':0,'error':'','coverage':0.,
                'restricted_items':[],'last_restricted':None}
    def snapshot(self,include_image=True):
        with self.lock:
            out=copy.deepcopy(self.data);out['chart']=list(self.chart);out['seq']=self.seq
            if include_image:out['jpeg']=self.jpeg
            return out
    def _update(self,**kw):
        with self.lock:self.data.update(kw)
    def running(self):
        return bool(self.thread and self.thread.is_alive())
    def start(self,source,mode,label,allowed=('red','green'),hold=.5,device='cpu'):
        if self.running():raise RuntimeError('Stop the current monitoring session first.')
        if mode=='RTSP':valid_rtsp(str(source))
        elif not Path(source).is_file():raise ValueError('Video does not exist.')
        self.stop_event=threading.Event()
        sid=self.store.start(label,mode)
        with self.lock:
            self.data=self.blank();self.data.update(session=sid,source=label,mode=mode,health='Starting')
            self.chart.clear();self.jpeg=None;self.seq+=1
        self.thread=threading.Thread(target=self._worker,args=(str(source),mode,sid,tuple(allowed),float(hold),device),daemon=True)
        self.thread.start();return sid
    def stop(self):self.stop_event.set()
    def wait(self,timeout=10):
        if self.thread:self.thread.join(timeout)
    def _capture_rtsp(self,source,q):
        idx=0;generation=0;started=time.monotonic();stop=self.stop_event
        while not stop.is_set():
            self._update(health='Connecting' if not generation else 'Reconnecting',flow='N/A',restricted_items=[])
            cap=cv2.VideoCapture(source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,3000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,3000])
            if not cap.isOpened():
                cap.release();stop.wait(1);continue
            generation+=1
            self._update(health='Streaming',reconnects=generation-1)
            try:
                while not stop.is_set():
                    ok,frame=cap.read()
                    if not ok:break
                    idx+=1
                    packet=(generation,idx,time.monotonic()-started,frame)
                    if q.full():
                        try:q.get_nowait()
                        except queue.Empty:pass
                        with self.lock:self.data['dropped']+=1
                    try:q.put_nowait(packet)
                    except queue.Full:pass
            finally:cap.release()
            if not stop.is_set():
                self._update(health='Reconnecting',flow='N/A',restricted_items=[])
                while not q.empty():
                    try:q.get_nowait()
                    except queue.Empty:break
                stop.wait(.5)
    def _worker(self,source,mode,sid,allowed,hold,device):
        rec=EventRecorder(self.store,sid);capture=None;reader=None
        status='Completed'
        try:
            import torch
            from ultralytics import YOLO
            from watchtower.monitor import visualize, DETECTOR
            from training.train_track_flow import LiveTrackFlow
            torch.set_num_threads(2);cv2.setNumThreads(1)
            det=YOLO(str(DETECTOR));runtime=LiveTrackFlow(round(hold*FPS));bank={'multi':True,'next':0}
            observed_tracks={};seen=set();last_gen=0;last_index=-1;processed=0;last_save=0.;last_emit=0.;last_wall=time.monotonic()
            start_wall=last_wall;source_fps=FPS
            if mode=='RTSP':
                q=queue.Queue(maxsize=3)
                reader=threading.Thread(target=self._capture_rtsp,args=(source,q),daemon=True);reader.start()
            else:
                capture=cv2.VideoCapture(source)
                from watchtower.video_input import video_metadata
                m=video_metadata(capture);source_fps=m['fps'];native_i=0;next_i=0;pending=None
                self._update(health='Analyzing')
            while not self.stop_event.is_set():
                if mode=='RTSP':
                    try:gen,idx,t,raw=q.get(timeout=.3)
                    except queue.Empty:continue
                    if gen!=last_gen or idx-last_index>4:
                        rec.close(ended=False)
                        runtime=LiveTrackFlow(round(hold*FPS));bank={'multi':True,'next':bank.get('next',0)}
                    last_gen=gen
                else:
                    if pending is None:
                        ok,raw=capture.read()
                        if not ok:break
                        pending=raw
                    idx=next_i;t=idx/FPS;gen=1
                    if (next_i+1)/FPS >= (native_i+1)/source_fps-1e-9:
                        pending=None;native_i+=1
                        # For high frame rate, advance to the source sample nearest the analysis clock.
                        while (native_i+1)/source_fps <= (next_i+1)/FPS+1e-9:
                            ok,_=capture.read()
                            if not ok:break
                            native_i+=1
                    next_i+=1
                if self.stop_event.is_set():break
                raw=cv2.resize(raw,(256,256),interpolation=cv2.INTER_AREA)
                result=det.predict(raw,verbose=False,device=device,imgsz=320,conf=.25)[0]
                jpg,ds,row=visualize(result,'UNKNOWN',None,None,idx,allowed,bank,runtime)
                row={**row,'detections':ds}
                # Do not allow stale packets to change a disconnected stream's visible state.
                if mode=='RTSP' and self.snapshot(False)['health']!='Streaming':
                    last_index=idx;continue
                for d in ds:
                    seen.add(d['id'])
                    if d.get('stable_color'):observed_tracks[d['id']]=d['stable_color']
                counts=Counter(observed_tracks.values());processed+=1
                rec.update(t,row,jpg,allowed)
                violations=[{'id':d['id'],'color':d['stable_color']} for d in restricted_items(ds,allowed)]
                with self.lock:
                    data=self.data;data['frames']=processed;data['scored']+=int(row['score'] is not None)
                    data['restricted_items']=violations if mode!='RTSP' or data['health']=='Streaming' else []
                    if violations:data['last_restricted']={'seconds':round(t,2),'items':violations}
                    data['unknown']+=int(row['status']=='UNKNOWN');data['idle']+=int(row['status']=='IDLE')
                    data['abnormal']+=int(row['status']=='ANOMALY');data['elapsed']=t+1/FPS
                    # Count only analyzed sample duration; dropped frames are not treated as normal.
                    data['observed_seconds']=processed/FPS;data['downtime_seconds']=data['abnormal']/FPS;data['idle_seconds']=data['idle']/FPS
                    data['coverage']=100*(processed-data['unknown'])/max(1,processed+data['dropped'])
                    data['counts']={c:counts[c] for c in LABELS};data['tracks']=len(seen)
                    data['flow']={'ANOMALY':'Abnormal','PENDING':'Normal','NORMAL':'Normal','IDLE':'Idle','UNKNOWN':'Unscored'}[row['status']]
                    data['score']=row['score'];data['velocity']=row['velocity']
                    data['fps']=processed/max(.001,time.monotonic()-start_wall)
                    if processed%4==0 or processed==1:self.chart.append((round(t,2),row['score']))
                    self.jpeg=jpg;self.seq+=1
                if t-last_save>=1 or processed==1:
                    self._update(incidents=len(self.store.incidents(sid,limit=10000)))
                    self.store.save(sid,self.snapshot(False));last_save=t
                last_index=idx
                if mode!='RTSP':
                    # Never run a recording faster than source time; slower inference remains honest.
                    self.stop_event.wait(max(0,start_wall+(idx+1)/FPS-time.monotonic()))
            if self.stop_event.is_set():status='Stopped'
        except Exception as e:
            status='Error'
            # Avoid exposing RTSP URL/credentials in UI or persisted errors.
            self._update(error=type(e).__name__+': monitoring failed; verify source and model settings.')
            print('Monitoring failure:',type(e).__name__,flush=True)
        finally:
            self.stop_event.set()
            if capture is not None:capture.release()
            if reader:reader.join(5)
            rec.close(ended=False)
            self._update(health=status,restricted_items=[],incidents=len(self.store.incidents(sid,limit=10000)))
            self.store.save(sid,self.snapshot(False),status)
