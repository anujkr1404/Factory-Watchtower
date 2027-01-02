"""Factory Watchtower v2: single-machine NiceGUI operations console."""
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
import base64, json, uuid, os, subprocess, sys
from nicegui import ui, app, run
from industrial.store import Store
from industrial.engine import Engine, valid_rtsp, color_policy_notice
from industrial.virtual_camera import URL
from industrial.analyst import evidence, local_summary, ask, read_reference
from industrial.report import pdf

ROOT=Path(__file__).resolve().parent
STORE=Store(ROOT/'runtime')
ENGINE=Engine(STORE)
DEMO=ROOT/'demo/60-second-demo.mp4'
UPLOADS=ROOT/'runtime/uploads';UPLOADS.mkdir(exist_ok=True)
STORE.prune_snapshots(7)
import time
for cached in UPLOADS.iterdir():
    if cached.is_file() and cached.stat().st_mtime < time.time()-7*86400:cached.unlink()
app.add_static_files('/evidence',STORE.evidence)
SIM=None
app.on_shutdown(ENGINE.stop)

CSS="""
:root{--bg:#0a1220;--panel:#142235;--edge:#293b51;--text:#e7eff7;--muted:#96a9bc;--teal:#55d9c8}
body,.q-page{background:var(--bg)!important;color:var(--text)!important;font-family:Inter,system-ui,-apple-system,sans-serif}
.nicegui-content{padding:0!important;gap:0!important}
.shell{width:100%;max-width:1800px;margin:auto;padding:10px 18px;gap:9px}
.topbar{height:50px;padding:0 18px;display:flex;align-items:center;background:#101d2d;border-bottom:1px solid var(--edge)}
.brand{font-weight:800;font-size:18px;letter-spacing:-.5px}.eyebrow{font-size:10px;font-weight:700;letter-spacing:1.8px;color:var(--teal);text-transform:uppercase}
.muted{color:var(--muted);font-size:12px}.panel{background:var(--panel)!important;border:1px solid var(--edge)!important;border-radius:12px!important;box-shadow:none!important;padding:10px!important;gap:6px}
.panel-title{font-size:15px;font-weight:700;letter-spacing:-.2px}.metric{min-width:112px;flex:1;background:#132135;border:1px solid #293b51;border-radius:11px;padding:7px 10px;gap:1px}
.metric-value{font-size:22px;line-height:1.2;font-weight:750;letter-spacing:-.7px}.subhead{font-size:11px;color:#9dafbf;font-weight:650;text-transform:uppercase;letter-spacing:.8px}
.video{width:100%;height:clamp(250px,calc(100vh - 305px),525px)!important;max-height:calc(100vh - 305px)!important;min-height:250px;object-fit:contain;background:#080f19;border:1px solid #2a3d52;border-radius:8px}.video .q-img__image{object-fit:contain!important;transition:none!important}.video .q-img__container{height:100%!important;position:absolute!important}.video > div:first-child{padding-bottom:0!important;height:100%!important}.video .q-img__content{height:100%}
.pip{height:9px;width:9px;border-radius:100%;display:inline-block}.divider{border-top:1px solid var(--edge);width:100%}
.q-tabs{background:#101d2d;padding:0 14px;border-bottom:1px solid var(--edge)}.q-tab{font-weight:650;text-transform:none}.q-tab--active{color:#55d9c8!important}
.q-tab-panels,.q-panel,.q-tab-panel{background:transparent!important;padding:0!important}.q-field--outlined .q-field__control:before{border-color:#405167}.q-field__native,.q-field__input{color:#e7eff7!important}
.q-card,.q-table__container{color:#e7eff7}.q-table__container{background:#142235}.q-table thead{background:#1c2d42;color:#aebed0}
.q-btn{border-radius:7px;font-weight:600;text-transform:none}.q-separator{background:#293b51}.q-markdown{color:#dce7ef}
.policy-banner{border:1px solid #405167;border-radius:8px;background:#17283c;padding:7px 10px;gap:2px;min-height:50px}.policy-banner.alert{border-color:#f6bd60;background:#392b16}.policy-banner.alert .policy-heading{color:#ffcf7a}.policy-banner.clear .policy-heading{color:#55d9a7}.policy-heading{font-size:13px;font-weight:750}.policy-detail{font-size:12px;color:#cbd5e1;line-height:1.25;overflow-wrap:anywhere}
.grid-main{display:grid;grid-template-columns:minmax(0,42%) minmax(0,58%);gap:12px;align-items:start;width:100%}
@media(max-width:960px){.grid-main{grid-template-columns:1fr}.video{max-height:480px}.shell{padding:12px}.topbar{padding:0 12px}}
"""

def start_sim():
    global SIM
    if SIM and SIM.poll() is None:return 'Virtual camera running'
    import socket
    try:
        with socket.create_connection(('127.0.0.1',8554),timeout=.3):return 'RTSP server already listening on local port 8554'
    except OSError:pass
    SIM=subprocess.Popen([sys.executable,'-m','industrial.virtual_camera'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return 'Starting local virtual camera'
def stop_sim():
    global SIM
    if SIM and SIM.poll() is None:
        SIM.send_signal(2); SIM=None
        return 'Stopping virtual camera'
    return 'No dashboard-owned virtual camera; use its terminal to stop it.'

def metric(title,initial='0',sub=''):
    with ui.column().classes('metric'):
        ui.label(title).classes('subhead')
        value=ui.label(initial).classes('metric-value')
        if sub:ui.label(sub).classes('muted')
    return value

def chart_options():
    return {'animation':False,'backgroundColor':'transparent','grid':{'left':40,'right':16,'top':12,'bottom':28},
      'tooltip':{'trigger':'axis'},'xAxis':{'type':'value','name':'seconds','axisLabel':{'color':'#9cafbf'}},
      'yAxis':{'type':'value','min':0,'minInterval':.2,'axisLabel':{'color':'#9cafbf'},'splitLine':{'lineStyle':{'color':'#293b51'}}},
      'series':[{'name':'Motion score','type':'line','showSymbol':False,'data':[],'lineStyle':{'color':'#55d9c8','width':2},
                 'markLine':{'silent':True,'symbol':'none','data':[{'yAxis':1}],'lineStyle':{'color':'#f6bd60','type':'dashed'},'label':{'color':'#f6bd60','formatter':'Threshold'}}}]}

def columns(names):
    return [{'name':k,'label':v,'field':k,'align':'left','sortable':True} for k,v in names]

def session_rows():
    return [{'id':r['id'],'mode':r['mode'],'source':r['source'],'started':r['started'][:19].replace('T',' '),'status':r['status'],
             'tracks':r['metrics'].get('tracks',0),'coverage':f"{r['metrics'].get('coverage',0):.1f}%",
             'downtime':f"{r['metrics'].get('downtime_seconds',0):.1f}s",'incidents':r['metrics'].get('incidents',0)} for r in STORE.sessions()]
def incident_rows(sid=None):
    return [{'id':e['id'],'session':e['session'],'kind':e['kind'],'severity':e['severity'],'start':f"{e['start_seconds']:.1f}s",
             'end':f"{e['end_seconds']:.1f}s",'workflow':e['workflow'],'tracks':', '.join(map(str,e['tracks']))} for e in STORE.incidents(sid)]

@ui.page('/')
def page():
    ui.add_css(CSS)
    ui.colors(primary='#23b8ab',secondary='#799bb5',accent='#55d9c8',positive='#55d9a7',negative='#ff6f79',warning='#f6bd60')
    ui.dark_mode(True)
    context={'upload':None,'upload_label':None,'seq':-1,'chart_seq':-1,'answer':'','refs':[]}
    with ui.row().classes('topbar w-full justify-between'):
        with ui.row().classes('items-center gap-3'):
            ui.icon('precision_manufacturing',size='28px').style('color:#55d9c8')
            with ui.column().classes('gap-0'):
                ui.label('FACTORY WATCHTOWER').classes('brand')
                ui.label('INDUSTRIAL VISION INTELLIGENCE').classes('eyebrow')
        with ui.row().classes('items-center gap-3'):
            ui.badge('LOCAL WORKSPACE',color='blue-grey-9')
            health=ui.badge('READY',color='blue-grey-8').classes('px-3 py-2')
    with ui.tabs().props('inline-label dense').classes('w-full') as tabs:
        live=ui.tab('Operations',icon='monitor_heart')
        history=ui.tab('Production history',icon='analytics')
        incidents=ui.tab('Incident center',icon='warning_amber')
        settings=ui.tab('Settings',icon='settings')
    with ui.tab_panels(tabs,value=live).classes('w-full'):
        with ui.tab_panel(live):
            with ui.column().classes('shell'):
                with ui.row().classes('w-full items-end justify-between gap-2'):
                    with ui.column().classes('gap-0'):
                        ui.label('LIVE OPERATIONS').classes('eyebrow')
                        source_title=ui.label('Conveyor line / No source selected').classes('text-xl font-bold')
                    with ui.row().classes('items-center gap-2'):
                        mode=ui.select(['Demo recording','Upload video','Virtual RTSP','RTSP camera'],value='Demo recording',label='Source').props('outlined dense').classes('w-48')
                        start=ui.button('Start monitoring',icon='play_arrow',color='primary')
                        stop=ui.button('Stop',icon='stop',color='blue-grey-8');stop.disable()
                with ui.row().classes('w-full gap-3 no-wrap'):
                    total=metric('Tracked switches','0','Unique track IDs')
                    flow=metric('Motion state','N/A','Model observation')
                    cover=metric('State coverage','0%','Observed / received')
                    downtime=metric('Abnormal time','0.0s','Analyzed samples')
                    evt=metric('Incidents','0','Confirmed events')
                with ui.element('div').classes('grid-main'):
                    with ui.card().classes('panel w-full'):
                        with ui.row().classes('w-full justify-between items-center'):
                            ui.label('Conveyor video').classes('panel-title')
                            fps=ui.label('0.0 FPS').classes('muted')
                        img=ui.image().classes('video').props('fit=contain no-transition no-spinner')
                        # A local, neutral idle placeholder rather than a missing-file request.
                        placeholder=base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="640" viewBox="0 0 640 640"><rect width="640" height="640" fill="#0b1524"/><rect x="294" y="263" width="52" height="40" rx="8" fill="none" stroke="#55d9c8" stroke-width="2"/><path d="M346 275l18-10v36l-18-10z" fill="none" stroke="#55d9c8" stroke-width="2"/><text x="320" y="350" text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="18">Awaiting monitoring source</text></svg>').decode()
                        img.set_source('data:image/svg+xml;base64,'+placeholder)
                        with ui.row().classes('w-full justify-between'):
                            timing=ui.label('00:00 · 0 frames').classes('muted')
                            conn=ui.label('Source ready').classes('muted')
                        upload=ui.upload(label='Upload conveyor recording',auto_upload=True,max_file_size=200*1024*1024).props('accept=.mp4,.mov,.avi,.mkv').classes('w-full')
                        upload.set_visibility(False)
                        rtsp=ui.input('Camera RTSP URL',value=URL,password=True,password_toggle_button=True).props('outlined dense').classes('w-full');rtsp.set_visibility(False)
                        upload_note=ui.label('Bundled 60-second sample · simulated footage').classes('muted')
                        async def on_upload(e):
                            f=e.file;name=Path(f.name).name;suffix=Path(name).suffix.lower()
                            if suffix not in ('.mp4','.mov','.avi','.mkv') or f.size()>200*1024*1024:
                                ui.notify('Unsupported video or size above 200 MB',type='negative');return
                            path=UPLOADS/(uuid.uuid4().hex+suffix)
                            await f.save(path)
                            try:
                                from watchtower.video_input import video_metadata
                                import cv2
                                cap=cv2.VideoCapture(str(path))
                                try:m=video_metadata(cap)
                                finally:cap.release()
                                context.update(upload=path,upload_label=name)
                                upload_note.set_text(f'{name} · {m["duration"]:.1f} s')
                                ui.notify('Recording ready',type='positive')
                            except Exception:
                                path.unlink(missing_ok=True);ui.notify('Invalid video or over 120 seconds',type='negative')
                        upload.on_upload(on_upload)
                        def source_change():
                            modeval=mode.value;upload.set_visibility(modeval=='Upload video');rtsp.set_visibility(modeval=='RTSP camera')
                            upload_note.set_text('Bundled 60-second sample · simulated footage' if modeval=='Demo recording' else ('Virtual camera loops the sample video' if modeval=='Virtual RTSP' else ('Choose an authorized camera' if modeval=='RTSP camera' else (context['upload_label'] or 'Choose a recording up to 120 seconds'))))
                        mode.on_value_change(lambda _:source_change())
                    with ui.column().classes('w-full gap-3'):
                        with ui.card().classes('panel w-full'):
                            with ui.row().classes('w-full justify-between items-center'):
                                ui.label('Production status').classes('panel-title')
                                ui.badge('Per-switch tracking',color='blue-grey-9')
                            with ui.row().classes('w-full gap-3 justify-between'):
                                red=metric('Red','0');green=metric('Green','0');black=metric('Black','0');throughput=metric('Tracks/min','0.0')
                            with ui.column().classes('policy-banner w-full') as policy_banner:
                                with ui.row().classes('items-center gap-2'):
                                    policy_icon=ui.icon('shield',size='18px')
                                    policy_heading=ui.label('Color policy — awaiting monitoring').classes('policy-heading')
                                policy_detail=ui.label('Restricted switch colors will be flagged here.').classes('policy-detail w-full')
                            with ui.row().classes('w-full items-center justify-between'):
                                ui.label('Motion anomaly score').classes('subhead')
                                score=ui.label('Score —').classes('muted')
                            chart=ui.echart(chart_options()).classes('w-full h-32')
                            flow_note=ui.label('No monitoring session.').classes('muted')
                        with ui.card().classes('panel w-full'):
                            with ui.row().classes('w-full justify-between items-center'):
                                ui.label('AI incident analyst').classes('panel-title')
                                ui.badge('EVIDENCE-GROUNDED',color='blue-grey-9')
                            scope=ui.select({'current':'Current monitoring session'},value='current',label='Evidence session').props('outlined dense').classes('w-full')
                            question=ui.input(placeholder='Ask about incidents, motion or switch counts').props('outlined dense').classes('w-full')
                            answer=ui.markdown('Select **Summarize evidence** or ask a question after monitoring.').classes('w-full').style('max-height:110px;overflow:auto;font-size:13px')
                            with ui.row().classes('w-full items-center gap-2'):
                                ask_btn=ui.button('Ask AI',icon='auto_awesome',color='primary')
                                summary_btn=ui.button('Summarize evidence',icon='description',color='blue-grey-8')
                                export_btn=ui.button('PDF',icon='picture_as_pdf',color='blue-grey-8')
                            def selected_evidence():
                                if scope.value=='current':return ENGINE.snapshot(False)
                                saved=next((r for r in STORE.sessions() if r['id']==scope.value),None)
                                return saved['metrics'] if saved else ENGINE.snapshot(False)
                            def summarize():
                                ev=evidence(STORE,selected_evidence())
                                context['answer']=local_summary(ev);answer.set_content(context['answer'])
                            async def query():
                                q=question.value.strip()
                                if not q:ui.notify('Enter a question',type='warning');return
                                if not key.value or not model.value:ui.notify('Configure your model and API key in Settings',type='warning');return
                                ev=evidence(STORE,selected_evidence(),q,context['refs'])
                                ask_btn.disable();answer.set_content('Analyzing saved evidence...')
                                try:
                                    result=await run.io_bound(ask,provider.value,key.value,model.value,endpoint.value,q,ev)
                                    context['answer']=result;answer.set_content(result)
                                except Exception as ex:answer.set_content('AI request failed: '+type(ex).__name__+'. Check model configuration or quota.')
                                finally:ask_btn.enable()
                            summary_btn.on_click(summarize);ask_btn.on_click(query)
                            export_btn.on_click(lambda:ui.download(pdf(evidence(STORE,selected_evidence()),context['answer']), 'watchtower-report.pdf'))
        with ui.tab_panel(history):
            with ui.column().classes('shell'):
                ui.label('Production history').classes('text-2xl font-bold')
                ui.label('Persistent session summaries. All durations are model-observed estimates, not PLC measurements.').classes('muted')
                with ui.row().classes('w-full gap-3'):
                    hs=metric('Sessions','0');ht=metric('Total tracked IDs','0');hd=metric('Observed abnormal time','0s');he=metric('Incidents','0')
                with ui.card().classes('panel w-full'):
                    hist_table=ui.table(columns=columns([('started','Started UTC'),('source','Source'),('mode','Mode'),('status','Status'),('tracks','Tracks'),('coverage','Coverage'),('downtime','Abnormal'),('incidents','Incidents')]),rows=[],row_key='id',pagination=10).classes('w-full')
                    with ui.row():
                        ui.button('Refresh',icon='refresh',color='blue-grey-8',on_click=lambda:refresh_history())
                        def history_export():
                            import csv,io
                            rows=session_rows();out=io.StringIO()
                            if rows:
                                writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                            ui.download(out.getvalue().encode(),'production-history.csv')
                        ui.button('Export CSV',icon='download',on_click=history_export)
                with ui.card().classes('panel w-full'):
                    ui.label('Switch counts by session').classes('panel-title')
                    hist_chart=ui.echart({'backgroundColor':'transparent','tooltip':{'trigger':'axis'},'legend':{'textStyle':{'color':'#aabccc'}},'xAxis':{'type':'category','data':[],'axisLabel':{'color':'#9cafbf'}},'yAxis':{'type':'value','axisLabel':{'color':'#9cafbf'}},'series':[{'name':c.title(),'type':'bar','stack':'counts','data':[],'itemStyle':{'color':color}} for c,color in [('red','#fb7185'),('green','#55d9a7'),('black','#94a3b8')]]}).classes('w-full h-64')
        with ui.tab_panel(incidents):
            with ui.column().classes('shell'):
                ui.label('Incident center').classes('text-2xl font-bold')
                ui.label('Review evidence, confirm observations and track response. Severity is configured, not a physical safety assessment.').classes('muted')
                with ui.card().classes('panel w-full'):
                    itable=ui.table(columns=columns([('id','Incident ID'),('session','Session'),('kind','Type'),('severity','Severity'),('start','Start'),('end','Last observed'),('tracks','Tracks'),('workflow','Status')]),rows=[],row_key='id',selection='single',pagination=10).classes('w-full')
                    ui.button('Refresh incidents',icon='refresh',color='blue-grey-8',on_click=lambda:refresh_incidents())
                    incident_detail=ui.column().classes('w-full')
                    def selected():
                        incident_detail.clear()
                        if not itable.selected:return
                        iid=itable.selected[0]['id']
                        e=next((x for x in STORE.incidents(limit=10000) if x['id']==iid),None)
                        if not e:return
                        with incident_detail:
                            with ui.row().classes('w-full gap-4 items-start'):
                                if STORE.snapshot(iid):ui.image('/evidence/'+iid+'.jpg').classes('w-72 rounded-lg')
                                with ui.column().classes('grow gap-2'):
                                    ui.label(f"{e['kind']} · {iid}").classes('panel-title')
                                    ui.label(f"Elapsed {e['start_seconds']:.2f}–{e['end_seconds']:.2f}s · {e['severity']} · track IDs {e['tracks']}").classes('muted')
                                    ui.label('Recovery observed' if e['observed_end'] else 'Recovery not confirmed').classes('muted')
                                    workflow=ui.select(['Open','Acknowledged','Resolved'],value=e['workflow'],label='Workflow').props('outlined dense')
                                    notes=ui.textarea('Operator notes',value=e['notes']).props('outlined').classes('w-full')
                                    def save():
                                        STORE.action(iid,workflow.value,notes.value);refresh_incidents();ui.notify('Incident updated',type='positive')
                                    ui.button('Save review',icon='save',on_click=save)
                    itable.on_select(lambda _:selected())
        with ui.tab_panel(settings):
            with ui.column().classes('shell'):
                ui.label('Monitoring settings').classes('text-2xl font-bold')
                with ui.row().classes('w-full gap-3 items-start'):
                    with ui.card().classes('panel grow'):
                        ui.label('Inference and policies').classes('panel-title')
                        device=ui.select(['cpu','mps'],value='cpu',label='Inference device').props('outlined dense').classes('w-full')
                        ui.label('Minimum sustained alert (seconds)').classes('muted')
                        hold=ui.slider(min=.5,max=3,step=.5,value=.5).props('label-always').classes('w-full')
                        allow=ui.select(['red','green','black'],value=['red','green'],multiple=True,label='Permitted switch colors').props('outlined dense use-chips').classes('w-full')
                        ui.label('Models are calibrated for the R01 viewpoint. Settings apply on the next monitoring session.').classes('muted')
                        ui.separator()
                        ui.label('Virtual RTSP camera').classes('panel-title')
                        ui.label(URL).classes('muted')
                        with ui.row():
                            ui.button('Start simulator',on_click=lambda:ui.notify(start_sim()),icon='play_arrow')
                            ui.button('Stop simulator',on_click=lambda:ui.notify(stop_sim()),icon='stop',color='blue-grey-8')
                    with ui.card().classes('panel grow'):
                        ui.label('Language model connection').classes('panel-title')
                        provider=ui.select(['Gemini','OpenAI-compatible'],value='Gemini',label='Provider').props('outlined dense').classes('w-full')
                        model=ui.input('Model identifier',placeholder='Your supported model ID').props('outlined dense').classes('w-full')
                        endpoint=ui.input('Base URL',value='https://api.openai.com/v1').props('outlined dense').classes('w-full')
                        key=ui.input('API key',password=True,password_toggle_button=True).props('outlined dense').classes('w-full')
                        ui.label('Key stays in this browser session/server memory. Only the submitted evidence and relevant SOP excerpts are sent when you click Ask AI.').classes('muted')
                        ui.separator()
                        ui.label('Optional maintenance reference').classes('panel-title')
                        ref_note=ui.label('No reference loaded').classes('muted')
                        async def ref_uploaded(e):
                            try:
                                context['refs']=read_reference(await e.file.read(),e.file.name)
                                ref_note.set_text(f'{Path(e.file.name).name} · {len(context["refs"])} text chunks')
                            except Exception:ui.notify('Unable to read the reference; use a text PDF, TXT or MD smaller than 10 MB.',type='negative')
                        ui.upload(label='Upload SOP (PDF / TXT / MD)',auto_upload=True,max_file_size=10*1024*1024,on_upload=ref_uploaded).props('accept=.pdf,.txt,.md').classes('w-full')
                        ui.button('Clear reference',color='blue-grey-8',on_click=lambda:(context.update(refs=[]),ref_note.set_text('No reference loaded')))
    def launch():
        try:
            selected_mode=mode.value
            if selected_mode=='Demo recording':source,kind,label=DEMO,'Replay','60-second demo (simulated)'
            elif selected_mode=='Upload video':
                if not context['upload']:raise ValueError('Upload a recording first.')
                source,kind,label=context['upload'],'Upload',context['upload_label']
            elif selected_mode=='Virtual RTSP':
                start_sim();source,kind,label=URL,'RTSP','Virtual camera (simulated)'
            else:
                source=rtsp.value;valid_rtsp(source);kind='RTSP';label='Authorized camera · '+str(urlsplit(source).hostname)
            ENGINE.start(source,kind,label,allow.value,hold.value,device.value);context['answer']='';answer.set_content('Monitoring in progress. Ask about the available evidence.')
            ui.notify('Monitoring session started',type='positive')
        except Exception as e:ui.notify(str(e) if isinstance(e,(ValueError,RuntimeError)) else 'Unable to start monitoring',type='negative')
    start.on_click(launch);stop.on_click(ENGINE.stop)
    def refresh_history():
        rows=STORE.sessions();hist_table.rows=session_rows();hist_table.update()
        hs.set_text(str(len(rows)));ht.set_text(str(sum(x['metrics'].get('tracks',0) for x in rows)))
        hd.set_text(f"{sum(x['metrics'].get('downtime_seconds',0) for x in rows):.1f}s");he.set_text(str(sum(x['metrics'].get('incidents',0) for x in rows)))
        r=list(reversed(rows[:12]));hist_chart.options['xAxis']['data']=[s['id'][:6] for s in r]
        for i,c in enumerate(['red','green','black']):hist_chart.options['series'][i]['data']=[s['metrics'].get('counts',{}).get(c,0) for s in r]
        hist_chart.update()
    def refresh_incidents():
        itable.rows=incident_rows();itable.update()
    def tick():
        s=ENGINE.snapshot();running=ENGINE.running()
        if running:start.disable();stop.enable()
        else:start.enable();stop.disable()
        health.set_text(s['health'].upper());health.props('color='+('teal-8' if s['health'] in ('Streaming','Analyzing') else 'orange-9' if s['health'] in ('Connecting','Reconnecting','Error') else 'blue-grey-8'))
        source_title.set_text('Conveyor line / '+s['source']);total.set_text(str(s['tracks']));flow.set_text(s['flow']);flow.style('color:'+('#ff6f79' if s['flow']=='Abnormal' else '#55d9a7' if s['flow']=='Normal' else '#e7eff7'));cover.set_text(f"{s['coverage']:.1f}%");downtime.set_text(f"{s['downtime_seconds']:.1f}s");evt.set_text(str(s['incidents']))
        for c,w in [('red',red),('green',green),('black',black)]:w.set_text(str(s['counts'][c]))
        throughput.set_text(f"{60*s['tracks']/max(s['elapsed'],.01):.1f}" if s['frames'] else '0.0')
        fps.set_text(f"{s['fps']:.1f} FPS");timing.set_text(f"{int(s['elapsed'])//60:02}:{int(s['elapsed'])%60:02} · {s['frames']} frames")
        conn.set_text(f"{s['dropped']} dropped · {s['reconnects']} reconnects")
        policy_state,policy_title,policy_text=color_policy_notice(s)
        notice=(policy_state,policy_title,policy_text)
        if context.get('policy_notice')!=notice:
            policy_banner.classes(replace=f'policy-banner w-full {policy_state}')
            policy_heading.set_text(policy_title);policy_detail.set_text(policy_text)
            policy_icon.set_name('warning_amber' if policy_state=='alert' else 'verified_user' if policy_state=='clear' else 'shield')
            policy_icon.style('color:'+('#f6bd60' if policy_state=='alert' else '#55d9a7' if policy_state=='clear' else '#96a9bc'))
            context['policy_notice']=notice
        score.set_text('Score —' if s['score'] is None else f"Score {s['score']:.2f}")
        flow_note.set_text(s['error'] or f"{s['unknown']} unscored · {s['idle_seconds']:.1f}s idle · Unscored is not normal.")
        if context['seq']!=s['seq']:
            if s['jpeg']:img.set_source('data:image/jpeg;base64,'+base64.b64encode(s['jpeg']).decode())
            else:img.set_source('data:image/svg+xml;base64,'+placeholder)
            context['seq']=s['seq']
        if s['seq']-context['chart_seq']>=12 or s['seq']<context['chart_seq'] or (not running and s['seq']!=context['chart_seq']):
            chart.options['series'][0]['data']=[[t,y] for t,y in s['chart']]
            chart.options['yAxis']['max']=max(1.2, max((y for _,y in s['chart'] if y is not None),default=0)*1.1)
            chart.update();context['chart_seq']=s['seq']
    def tab_changed(e):
        if e.value==history.props['name']:refresh_history()
        if e.value==incidents.props['name']:refresh_incidents()
    tabs.on_value_change(tab_changed)
    def refresh_scope():
        options={'current':'Current monitoring session',**{r['id']:f"{r['source']} · {r['started'][:16].replace('T',' ')} UTC" for r in STORE.sessions(25)}}
        if options!=scope.options:scope.set_options(options,value=scope.value if scope.value in options else 'current')
    scope.on_value_change(lambda _: (context.update(answer=''),answer.set_content('Select Summarize evidence or ask AI.')))
    refresh_history();refresh_incidents();refresh_scope()
    ui.timer(.2,tick);ui.timer(3,refresh_scope)

if __name__ in ('__main__','__mp_main__'):
    ui.run(host='127.0.0.1',port=8510,title='Factory Watchtower | Operations',reload=False,show=False)
