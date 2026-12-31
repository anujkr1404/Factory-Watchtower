"""Decode a locally uploaded recording into the camera-specific 20 FPS pipeline."""
from pathlib import Path
from contextlib import contextmanager
import tempfile, math
import cv2

FPS=20
MAX_SECONDS=120
MAX_BYTES=200*1024*1024

@contextmanager
def video_file(data, filename):
    if not data or len(data)>MAX_BYTES:raise ValueError("Choose a video smaller than 200 MB.")
    suffix=Path(filename).suffix.lower()
    if suffix not in (".mp4",".mov",".avi",".mkv"):raise ValueError("Choose an MP4, MOV, AVI or MKV video.")
    with tempfile.TemporaryDirectory(prefix="watchtower-video-") as temp:
        path=Path(temp)/("upload"+suffix);path.write_bytes(data)
        yield path,Path(temp)

def video_metadata(cap):
    if not cap.isOpened():raise ValueError("Cannot decode this video. Try MP4.")
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or not 1<=fps<=120 or count<1:raise ValueError("Video has no usable frame-rate or length metadata.")
    seconds=count/fps
    if seconds>MAX_SECONDS+0.1:raise ValueError(f"Select a recording of {MAX_SECONDS} seconds or less.")
    if not w or not h:raise ValueError("Invalid video dimensions.")
    return {"fps":fps,"source_frames":count,"duration":seconds,"frames":max(1,round(seconds*FPS)),"width":w,"height":h}

def inspect_video(data,filename):
    with video_file(data,filename) as (path,_):
        cap=cv2.VideoCapture(str(path))
        try:
            m=video_metadata(cap);ok,image=cap.read()
            if not ok:raise ValueError("Cannot read the first frame.")
            image=cv2.resize(image,(256,256),interpolation=cv2.INTER_AREA)
            ok,jpg=cv2.imencode(".jpg",image)
            if not ok:raise ValueError("Cannot create preview.")
            return {**m,"preview":jpg.tobytes()}
        finally:cap.release()

@contextmanager
def decoded_frames(data,filename):
    with video_file(data,filename) as (path,temp):
        cap=cv2.VideoCapture(str(path));dest=temp/"frames";dest.mkdir()
        try:
            m=video_metadata(cap);n=0;index=0
            while True:
                ok,image=cap.read()
                if not ok:break
                image=cv2.resize(image,(256,256),interpolation=cv2.INTER_AREA)
                # Emit the nearest causal source sample at the analysis clock.
                while n<m["frames"] and n/FPS<(index+1)/m["fps"]-1e-9:
                    if not cv2.imwrite(str(dest/f"{n:05d}.jpg"),image,[cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise OSError("Cannot decode recording to local frames.")
                    n+=1
                index+=1
                if index>m["source_frames"]+1:break
            if n<1:raise ValueError("Recording contains no decodable frames.")
            if n!=m["frames"]:raise ValueError("Video ended before its indicated duration. Re-export as MP4.")
        finally:cap.release()
        yield dest,{**m,"frames":n}
