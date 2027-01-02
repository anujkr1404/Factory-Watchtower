"""Loopback-only RTSP simulation using the provided sample video."""
import argparse, os, shutil, subprocess, time, signal
from pathlib import Path
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parents[1]
URL='rtsp://127.0.0.1:8554/conveyor'
def main():
    p=argparse.ArgumentParser();p.add_argument('--video',default=str(ROOT/'demo/60-second-demo.mp4'));a=p.parse_args()
    mediamtx=shutil.which('mediamtx') or '/opt/homebrew/bin/mediamtx'
    if not Path(mediamtx).is_file():raise SystemExit('Install MediaMTX first (brew install mediamtx).')
    config=ROOT/'industrial'/'mediamtx.yml'
    server=subprocess.Popen([mediamtx,str(config)])
    pub=None
    try:
        time.sleep(1)
        if server.poll() is not None:raise RuntimeError('MediaMTX did not start (port already in use?)')
        pub=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','warning','-re','-stream_loop','-1','-i',a.video,'-an','-c:v','libx264','-preset','ultrafast','-tune','zerolatency','-r','20','-g','20','-pix_fmt','yuv420p','-f','rtsp','-rtsp_transport','tcp',URL])
        print('Virtual camera:',URL,flush=True)
        while server.poll() is None and pub.poll() is None:time.sleep(.5)
    except KeyboardInterrupt:pass
    finally:
        for proc in (pub,server):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:proc.wait(4)
                except subprocess.TimeoutExpired:proc.kill()
if __name__=='__main__':main()
