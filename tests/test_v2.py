from pathlib import Path
import json, time
from industrial.store import Store
from industrial.engine import Engine, EventRecorder, valid_rtsp
from industrial.analyst import evidence, local_summary, read_reference, retrieve, ask
from industrial.report import pdf
from pypdf import PdfReader
from io import BytesIO

def test_store_history(tmp_path):
    s=Store(tmp_path);i=s.start('Demo','Replay');s.save(i,{'frames':12,'counts':{'red':1}},'Completed')
    assert Store(tmp_path).sessions()[0]['metrics']['counts']['red']==1
    assert s.sessions()[0]['status']=='Completed'

def test_event_evidence_and_review(tmp_path):
    s=Store(tmp_path);sid=s.start('Demo','Replay');r=EventRecorder(s,sid)
    d={'id':1,'color':'black','stable_color':'black'}
    row={'status':'ANOMALY','score':2.,'detections':[d],'track_motion':[{'id':1,'confirmed':True}]}
    r.update(2,row,b'jpeg',('red','green'));r.update(3,row,b'jpeg',('red','green'))
    r.update(4,{'status':'NORMAL','score':.2,'detections':[],'track_motion':[]},b'',('red','green'))
    events=s.incidents(sid);assert len(events)==2
    assert all(e['end_seconds']==3 and e['observed_end'] for e in events)
    e=events[0];assert s.snapshot(e['id']).read_bytes()==b'jpeg'
    s.action(e['id'],'Acknowledged','Check conveyor');assert any(e['workflow']=='Acknowledged' for e in s.incidents(sid))

def test_unknown_does_not_trigger_alarm(tmp_path):
    s=Store(tmp_path);sid=s.start('Demo','Replay');r=EventRecorder(s,sid)
    r.update(2,{'status':'UNKNOWN','score':None,'detections':[],'track_motion':[]},b'',('red','green'))
    assert not s.incidents(sid)

def test_interrupted_event_not_marked_recovered(tmp_path):
    s=Store(tmp_path);sid=s.start('Demo','Replay');r=EventRecorder(s,sid)
    r.update(2,{'status':'ANOMALY','score':2,'detections':[{'id':3,'color':'red','stable_color':'red'}],'track_motion':[{'id':3,'confirmed':True}]},b'',('red','green'))
    r.close(ended=False)
    assert s.incidents(sid)[0]['observed_end']==0

def test_rtsp_url():
    import pytest
    assert valid_rtsp('rtsp://127.0.0.1:8554/conveyor').hostname=='127.0.0.1'
    with pytest.raises(ValueError):valid_rtsp('file:///etc/passwd')

def test_reference_retrieval():
    refs=read_reference(b'Conveyor stoppage: inspect the belt and follow maintenance procedures.','manual.txt')
    assert retrieve('conveyor stoppage',refs)[0]['file']=='manual.txt'
    assert retrieve('unrelated weather',refs)==[]

def test_pdf_report(tmp_path):
    s=Store(tmp_path);snap=Engine.blank();snap.update(session=s.start('Demo','Replay'),frames=20,tracks=2,coverage=95.)
    ev=evidence(s,snap);ans=local_summary(ev);assert 'Rule-based' in ans
    r=PdfReader(BytesIO(pdf(ev,ans)));t=' '.join(p.extract_text() for p in r.pages)
    assert 'Watchtower' in t and '95.0%' in t and 'Rule-based' in t

def test_llm_goes_only_on_request(monkeypatch):
    import industrial.analyst as a
    def fake(provider,key,model,endpoint,question,ev):
        assert 'monitoring' in ev and question=='What happened?'
        return 'Evidence-grounded test response'
    monkeypatch.setattr(a.llm_assistant,'ask',fake)
    assert ask('Gemini','dummy','test','','What happened?',{'monitoring':{}}).startswith('Evidence')

def test_replay_worker_actual_models(tmp_path,monkeypatch):
    # Actual inference on a short clip from the bundled sample, no retraining.
    import cv2
    src=Path(__file__).resolve().parents[1]/'demo/60-second-demo.mp4'
    dst=tmp_path/'short.mp4';cap=cv2.VideoCapture(str(src))
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'mp4v'),20,(w,h))
    for _ in range(40):
        ok,f=cap.read()
        if ok:out.write(f)
    cap.release();out.release()
    s=Store(tmp_path/'data');e=Engine(s);e.start(dst,'Replay','Test replay');e.wait(20)
    if e.running():e.stop();e.wait(5)
    assert e.snapshot(False)['frames']==40
    assert s.sessions()[0]['status']=='Completed'


def test_bundled_sop_reference():
    path=Path(__file__).resolve().parents[1]/"demo/conveyor-maintenance-sop.pdf"
    refs=read_reference(path.read_bytes(),path.name)
    assert len(refs)==4
    assert any(r["page"]==1 for r in retrieve("motion anomaly stoppage inspection",refs))
    assert any(r["page"]==2 for r in retrieve("black switch color policy mismatch",refs))

def test_live_restricted_item_notice():
    from industrial.engine import restricted_items, color_policy_notice
    ds=[{'id':1,'color':'black','stable_color':'black'},
        {'id':2,'color':'green','stable_color':'green'},
        {'id':3,'color':'black','stable_color':None}]
    assert [d['id'] for d in restricted_items(ds,('red','green'))]==[1]
    assert restricted_items(ds,('red','green','black'))==[]
    snap=Engine.blank()
    assert color_policy_notice(snap)[0]=='idle'
    snap.update(health='Analyzing',frames=20,flow='Normal',
                restricted_items=[{'id':1,'color':'black'}],
                last_restricted={'seconds':.95,'items':[{'id':1,'color':'black'}]})
    state,title,detail=color_policy_notice(snap)
    assert state=='alert' and title=='Restricted item detected' and 'BLACK not allowed (track 1)' in detail
    assert snap['flow']=='Normal'
    snap['restricted_items']=[]
    assert color_policy_notice(snap)[0]=='clear' and 'Last detected' in color_policy_notice(snap)[2]
    snap.update(health='Reconnecting',restricted_items=[{'id':1,'color':'black'}])
    assert color_policy_notice(snap)[0]=='idle'
    assert color_policy_notice(Engine.blank())[0]=='idle'
