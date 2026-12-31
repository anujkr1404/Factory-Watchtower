import tempfile, unittest
from pathlib import Path
import numpy as np
import cv2
from watchtower.monitor import multi_associate
from watchtower.report_pdf import report_pdf
from watchtower.video_input import inspect_video, decoded_frames

class CoreTests(unittest.TestCase):
    def test_distinct_switches(self):
        bank={"next":0}
        for i in range(7):
            boxes=[(.9,np.array([20+i,70,50+i,120]),"red",1),(.8,np.array([90+i,70,120+i,120]),"green",2),(.7,np.array([160+i,70,190+i,120]),"black",3),(.5,np.array([21+i,71,51+i,121]),"red",4)]
            result=multi_associate(boxes,i,bank)
        self.assertEqual(len(result),3)
        self.assertEqual({r[4]["stable"] for r in result},{"red","green","black"})
    def test_video_decode(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.mp4";w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*"mp4v"),20,(256,256))
            for i in range(20):w.write(np.full((256,256,3),i*5,np.uint8))
            w.release()
            info=inspect_video(p.read_bytes(),p.name)
            self.assertEqual(info["frames"],20)
            with decoded_frames(p.read_bytes(),p.name) as (folder,m):
                self.assertEqual(len(list(folder.glob("*.jpg"))),20)
    def test_pdf(self):
        evidence={"aggregate":{"frames":10,"unknown_frames":2,"scored_frames":8},"switch_counts":{"red":1},"events":[],"recordings":[],"completed_recordings":1,"planned_recordings":1}
        pdf=report_pdf(evidence,{"question":"Summary","answer":"Observed one red switch."})
        self.assertTrue(pdf.startswith(b'%PDF'))
if __name__=="__main__":unittest.main()
