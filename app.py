"""Factory Watchtower: compact single-screen local conveyor monitoring POC."""
from pathlib import Path
from collections import Counter
import html,json,time,hashlib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from watchtower.monitor import ROOT,DETECTOR,FLOW,analyze_minute
from watchtower.llm_assistant import ask
from watchtower.report_pdf import report_pdf
from watchtower.video_input import inspect_video,decoded_frames

st.set_page_config(page_title="Factory Watchtower",page_icon="🏭",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
.stApp{background:linear-gradient(125deg,#f3f7ff,#eaf7f5 70%,#f3f7ff)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"]{padding:2.4rem 1rem .3rem;max-width:none;}
[data-testid="stVerticalBlock"]{gap:.65rem}
[data-testid="stSidebar"]{background:#eef3fa}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.8rem}
[data-testid="stSidebar"] h3{padding:4px 0 10px!important;line-height:1.4!important;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"]{margin-bottom:4px;line-height:1.4;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{line-height:1.5!important;}
.sidebar-recording{border:1px solid #53677966;border-radius:9px;padding:10px 12px;margin:2px 0 8px;line-height:1.5;}
.sidebar-recording small{display:block;font-size:11px;color:#9aaec2;line-height:1.5;}
.sidebar-recording strong{display:block;font-size:14px;margin:3px 0 5px;line-height:1.45;}

.hero{padding:6px 12px;border-radius:9px;margin-bottom:6px;background:linear-gradient(110deg,#172d4c,#126987,#1197a0);color:white;display:flex;align-items:center;justify-content:space-between;gap:8px}
.hero b{font-size:20px;letter-spacing:.15px}.hero small{color:#e0f2fe;font-size:11px;display:inline;margin-left:10px}
.badge{background:#ffffff22;padding:4px 8px;border-radius:7px;font-size:11px;font-weight:700;white-space:nowrap}
.card{background:#fff;border:1px solid #d9e6ee;padding:8px 10px;border-radius:10px;margin:0 0 9px;box-shadow:0 2px 9px #1637550c}
.card-eyebrow{display:block;padding:0 0 7px;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.55px;color:#8da2b7;}
.card strong{font-size:20px;color:#152844}
.card small{display:block;color:#516779;font-size:12px}
.counts{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:0 0 9px;}
.count{padding:6px 5px;border-radius:8px;background:#fff;border:1px solid #dde7ef;text-align:center;font-size:12px;color:#42566a}
.count strong{font-size:20px;display:block;color:#172d4c}
h3{font-size:17px!important;padding:4px 0 2px!important;margin:0!important;line-height:1.3!important}
[data-testid="stCaptionContainer"] p{font-size:11.5px!important;margin:0}
[data-testid="stImage"]{margin-inline:auto;width:100%;}[data-testid="stImage"] img{object-fit:contain;display:block;margin-inline:auto;width:100%;max-height:min(500px,50vh)}[data-testid="stImage"] [data-testid="stCaptionContainer"]{text-align:center;}

/* Stretch both main columns to a common bottom edge; preserve compact content. */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-panel_video){align-items:stretch;}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-panel_video)>[data-testid="stColumn"]{display:flex;flex-direction:column;}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-panel_video)>[data-testid="stColumn"]>div{flex:1;min-height:0;}
.st-key-panel_video{min-height:calc(100vh - 7.2rem);flex:1;}
.st-key-panel_status{min-height:0;}
.st-key-panel_ai{min-height:0;flex:1;}
[data-testid="stColumn"]:has(.st-key-panel_status)>[data-testid="stVerticalBlock"]{height:100%;}
[data-testid="stColumn"]:has(.st-key-panel_status)>[data-testid="stVerticalBlock"]>div:has(> .st-key-panel_ai){flex:1;display:flex;flex-direction:column;}

@media(max-height:760px){.st-key-panel_video,.st-key-panel_status,.st-key-panel_ai{min-height:0}}
.section-title{font-weight:700;font-size:17px;line-height:1.4;padding:0 0 11px;margin:0;display:block;}
.section-intro{font-size:12px;line-height:1.5;padding:0 0 11px;margin-top:-2px;color:#9aaec2;display:block;}
.small-heading{font-size:12px;font-weight:700;line-height:1.4;margin:0 0 8px;}
.st-key-panel_status .card{padding:7px 9px;}.st-key-panel_status .card strong{font-size:17px;}
.st-key-panel_status .card small{font-size:11px;line-height:1.35;}
.st-key-panel_status .count{padding:7px 3px;}
.st-key-panel_ai .section-title{padding-bottom:7px;}
</style>""",unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Monitoring setup")
    scope="Video recording"
    upload=st.file_uploader("Upload conveyor video",type=["mp4","mov","avi","mkv"],help="Select a recording up to 120 seconds from the supported conveyor camera view. Processing stays local.")
    source_id=None;metadata=None;video_data=None
    sample_file=ROOT/"demo"/"60-second-demo.mp4"
    if sample_file.is_file() and "bundled_demo_sha256" not in st.session_state:
        st.session_state.bundled_demo_sha256=hashlib.sha256(sample_file.read_bytes()).hexdigest()
    if upload is not None:
        video_data=upload.getvalue()
        source_id=hashlib.sha256(video_data).hexdigest()
        if st.session_state.get("video_metadata_id")!=source_id:
            try:
                st.session_state.video_metadata=inspect_video(video_data,upload.name)
                st.session_state.video_metadata_id=source_id
            except Exception as e:
                st.error(f"Cannot open video: {e}")
        if st.session_state.get("video_metadata_id")==source_id:
            metadata=st.session_state.video_metadata
            st.markdown(f'<div class="sidebar-recording"><small>RECORDING</small><strong>{html.escape(Path(upload.name).stem)}</strong><small>{metadata["duration"]:.1f} seconds · {metadata["frames"]:,} analysis frames</small></div>',unsafe_allow_html=True)
            if abs(metadata["width"]/metadata["height"]-1)>.05:st.warning("This model expects the original square conveyor camera view; other views may be unreliable.")
    rate=st.slider("Playback display rate (frames/s)",4,20,12)
    with st.expander("Motion and color policy"):
        allowed=st.multiselect("Accepted switch colors",["red","green","black"],default=["red","green"])
        device=st.selectbox("Inference device",["mps","cpu"],index=0,help="Use CPU if your Mac does not support MPS.")
        hold_seconds=st.slider("Minimum alert duration (seconds)",0.5,3.0,1.0,0.5,help="Video is normalized to 20 analysis frames per second. Playback rate only changes display speed.")
        persistence=int(round(20*hold_seconds))
    with st.expander("AI assistant setup",expanded=True):
        provider=st.selectbox("Provider",["Gemini","OpenAI-compatible"])
        model=st.text_input("Model name",value="",placeholder="Enter your provider's model ID")
        key=st.text_input("API key",type="password",help="Only held in this session; no key is written to disk.")
        endpoint=st.text_input("Base URL",value="https://api.openai.com/v1",disabled=provider=="Gemini")
    configured=bool(key.strip() and model.strip())
    st.caption("Recorded video monitoring · local computer vision. AI receives structured evidence only.")

st.markdown(f'<div class="hero"><div><b>Factory Watchtower</b><small>Production line monitoring · YOLO26n + CNN-LSTM + generative AI</small></div><span class="badge">{"AI configured" if configured else "CV-only · no API"}</span></div>',unsafe_allow_html=True)
if not (DETECTOR).is_file() or not (ROOT/"models/track_flow.pt").is_file():st.error("Trained model files are missing. See models/README.md for setup.");st.stop()

if st.session_state.get("batch",{}).get("source_id")!=source_id:
    for statekey in ("result","batch","ai_answer"):st.session_state.pop(statekey,None)
previous=st.session_state.get("result")
left,right=st.columns([0.425,0.575],gap="small")
with left, st.container(border=True,key="panel_video"):
    st.markdown('<div class="section-title">Conveyor video</div>',unsafe_allow_html=True)
    display=st.empty()
    progress=st.empty()
    c1,c2=st.columns(2)
    run=c1.button("▶ Start detection",type="primary",width="stretch",disabled=metadata is None)
    replay=c2.button("↻ Replay",width="stretch",disabled=previous is None)
    st.caption("Recorded video • real-time model inference")
    if previous and not run and not replay and len(previous["frames"])>1:
        ix=st.slider("Inspect latest recording",0,len(previous["frames"])-1,len(previous["frames"])-1)
    else:ix=None
with right:
    with st.container(border=True,key="panel_status"):
        st.markdown('<div class="section-title">Live production status</div>',unsafe_allow_html=True)
        current, colorcounts=st.columns([1.45,1],gap="small")
        with current: flowcard=st.empty()
        with colorcounts:
            st.markdown('<div class="small-heading">Switch counts</div>',unsafe_allow_html=True)
            counts=st.empty()
        chartslot=st.empty()
        incidents=st.empty()
        st.caption("🟢 Normal · 🔴 Abnormal · 🔵 Idle · — Unscored · Dashed: threshold")
    with st.container(border=True,key="panel_ai"):
        st.markdown('<div class="section-title">AI incident analyst</div>',unsafe_allow_html=True)
        qcol,sendcol=st.columns([3,1],gap="small")
        question=qcol.text_input("Ask about recording",placeholder="Ask what happened and when…",label_visibility="collapsed")
        ask_btn=sendcol.button("Ask AI",disabled=not configured or previous is None or run,width="stretch",type="primary")
        rcol,ecol=st.columns(2,gap="small")
        report_btn=rcol.button("Generate incident report",disabled=not configured or previous is None or run,width="stretch")
        detail=ecol.popover("Results & export",width="stretch")
        answerbox=st.container(height=120,border=True)

def count_html(c):
    return '<div class="counts">'+''.join(f'<div class="count">{symbol} {label}<strong>{int(c.get(label.lower(),0))}</strong></div>' for label,symbol in [("Red","🔴"),("Green","🟢"),("Black","⚫")])+'</div>'
def show_status(recording,row=None,processed=0,totals=None,alert_frames=0,unknown_frames=0):
    status=row["status"] if row else "READY"
    visible_status={"PENDING":"NORMAL","NORMAL":"NORMAL","ANOMALY":"ABNORMAL","UNKNOWN":"—","IDLE":"IDLE","READY":"READY"}[status]
    fg={"ANOMALY":"#b91c1c","NORMAL":"#08753a","UNKNOWN":"#9a6000","PENDING":"#08753a","IDLE":"#338db5","READY":"#175d85"}[status]
    score="—" if not row or row["score"] is None else f'{row["score"]:.3f}'
    speed="—" if not row or row["velocity"] is None else f'{row["velocity"]:.2f} px/frame'
    seen=", ".join(f'{d["stable_color"] or (d["color"]+"?")} • ID {d["id"]}' for d in row["detections"]) if row else ""
    flowcard.markdown(f'<div class="card"><div class="card-eyebrow">{html.escape(recording)}</div><strong style="color:{fg}">{visible_status}</strong><small>Score: {score} · Motion: {speed}</small><small>Switch: {html.escape(seen or "None visible")}</small><small>{processed:,} frames · {alert_frames:,} alert · {unknown_frames:,} unknown</small><small>State coverage: {((processed-unknown_frames)/max(1,processed)):.1%}</small></div>',unsafe_allow_html=True)
    counts.markdown(count_html(totals or {}),unsafe_allow_html=True)

chart_calls=0
def compact_chart(rows,threshold):
    global chart_calls
    chart_calls+=1
    fig=go.Figure(go.Scatter(x=[r["frame"] for r in rows],y=[r["score"] for r in rows],line=dict(color="#176da0",width=2),connectgaps=False,showlegend=False))
    fig.add_hline(y=threshold,line_dash="dash",line_color="#d33a40")
    if not rows:
        fig.update_xaxes(range=[0,metadata["frames"] if metadata else 1200]);fig.update_yaxes(range=[0,max(1.25,threshold*1.3)])
        fig.add_annotation(text="Awaiting detection",xref="paper",yref="paper",x=.5,y=.46,showarrow=False,font=dict(size=12,color="#9aaec2"))
    fig.update_layout(template="plotly_white",height=150,margin=dict(l=30,r=8,t=8,b=25),xaxis_title="Frame",yaxis_title="Score",font=dict(size=10))
    chartslot.plotly_chart(fig,width="stretch",config={"displayModeBar":False},key=f"flow_chart_{chart_calls}")

def batch_view(result,batch):
    alls=batch["summaries"]
    aggregate={k:sum(r.get(k,0) for r in alls) for k in ("frames","scored_frames","unknown_frames","idle_frames","anomaly_frames","normal_frames","unique_tracks")}
    totals={c:sum(r["switch_counts"][c] for r in alls) for c in ("red","green","black")}
    events=[{"recording":r["recording"],**e} for r in alls for e in r["events"]]
    evidence={"scope":batch["scope"],"completed_recordings":len(alls),"planned_recordings":batch["planned"],"aggregate":aggregate,"switch_counts":totals,"recordings":alls,"events":events,"note":"Uploaded recording processed locally. Independent switch trajectories are analyzed by a CNN-LSTM plus explicit motion guard. Idle requires matching the known empty-belt view; unknown is not normal. Frames use a 20 FPS analysis clock. The camera-specific proof of concept is not validated for production. The original bundled sample was composited from R01 imagery; do not interpret it as captured factory footage."}
    return aggregate,totals,events,evidence

if run:
    st.session_state.pop("ai_answer",None);st.session_state.pop("result",None);st.session_state.pop("batch",None)
    jobs=[("recording","Uploaded recording")]
    batch=[];completed=Counter();total_colors=Counter()
    answerbox.info("Processing the vision evidence. AI questions are enabled when replay finishes.")
    compact_chart([],1)
    incidents.info("Monitoring for incidents…")
    try:
        for j,(source,cid) in enumerate(jobs):
            recording=Path(upload.name).stem;stat=Counter();current_tracks={};seen_rows=[];clock=[0.]
            progress.progress(j/len(jobs),text=f"{j+1}/{len(jobs)} · {recording}")
            def callback(i,n,image,row):
                stat[row["status"]]+=1;seen_rows.append(row)
                for d in row["detections"]:
                    if d["stable_color"] is not None:current_tracks[d["id"]]=d["stable_color"]
                if i%2==0 or i==n-1:
                    now=time.monotonic()
                    if clock[0]:time.sleep(max(0.,2/rate-(now-clock[0])))
                    display.image(image,caption=f"{recording} · {i+1}/{n}",width="stretch")
                    progress.progress((j+(i+1)/n)/len(jobs),text=f"{j+1}/{len(jobs)} · {recording} · Frame {i+1}/{n}")
                    show_status(recording,row,completed["frames"]+i+1,total_colors+Counter(current_tracks.values()),completed["anomaly_frames"]+stat["ANOMALY"],completed["unknown_frames"]+stat["UNKNOWN"])
                    clock[0]=time.monotonic()
            with decoded_frames(video_data,upload.name) as (folder,video_info):
                result=analyze_minute(folder,allowed=tuple(allowed),callback=callback,device=device,persistence_frames=persistence)
            result["summary"]["input_video"]={"filename":upload.name,"source_fps":video_info["fps"],"duration_seconds":video_info["duration"],"analysis_fps":20,"source_type":"synthetic demonstration recording" if source_id==st.session_state.get("bundled_demo_sha256") else "user-provided recording; provenance unverified"}
            result["recording"]=recording;sm=result["summary"];batch.append({"recording":recording,**sm})
            completed.update({k:sm[k] for k in ("frames","anomaly_frames","unknown_frames")})
            total_colors.update(sm["switch_counts"])
            st.session_state.result=result;st.session_state.batch={"scope":scope,"source_id":source_id,"summaries":batch.copy(),"planned":len(jobs)}
            compact_chart(result["rows"],sm["threshold"])
            incidents.markdown(f'**Incidents:** {sum(len(r["events"]) for r in batch)} • Completed {len(batch)}/{len(jobs)}')
        st.rerun()
    except Exception as e:
        st.error(f"Processing failed: {type(e).__name__}: {e}")
        st.stop()

if not previous:
    if metadata:
        display.image(metadata["preview"],caption="Ready · selected recording",width="stretch")
        progress.progress(0.,text=f'Ready · 0/{metadata["frames"]:,} frames')
    else:
        display.markdown('<div style="height:min(500px,50vh);border:1px dashed #536779;border-radius:12px;display:grid;place-items:center;color:#9aaec2;text-align:center;padding:24px"><div><b style="font-size:18px">No video selected</b><br>Upload a conveyor recording to begin monitoring.</div></div>',unsafe_allow_html=True)
        progress.progress(0.,text="Awaiting recording")
    show_status("Ready");compact_chart([],1);incidents.info("No analyzed recording yet.")
    answerbox.info("Upload and analyze a recording to enable incident analysis.")
    with detail:st.caption("Results and exports appear after detection.")
    st.stop()

result=st.session_state.result
batch=st.session_state.get("batch",{"scope":"Single recording","summaries":[{"recording":result.get("recording",result["clip"]),**result["summary"]}],"planned":1})
aggregate,totals,events,evidence=batch_view(result,batch)
recording=result.get("recording",result["clip"])
if replay:
    for i in range(0,len(result["frames"]),2):
        display.image(result["frames"][i],caption=f"{recording} · {i+1}/{len(result['frames'])}",width="stretch")
        show_status(recording,result["rows"][i],aggregate["frames"],totals,aggregate["anomaly_frames"],aggregate["unknown_frames"])
        time.sleep(2/rate)
    ix=len(result["frames"])-1
ix=len(result["frames"])-1 if ix is None else ix
display.image(result["frames"][ix],caption=f"{recording} · Frame {ix+1}/{len(result['frames'])}",width="stretch")
progress.progress(len(batch["summaries"])/max(1,batch["planned"]),text=f"Completed {len(batch['summaries'])}/{batch['planned']} recordings")
show_status(recording,result["rows"][ix],aggregate["frames"],totals,aggregate["anomaly_frames"],aggregate["unknown_frames"])
compact_chart(result["rows"],result["summary"]["threshold"])
if events:
    latest=events[-1];incidents.markdown(f'**{len(events)} incidents** · Last: {latest["kind"]}  \n{latest["recording"]} · frames {latest["start_frame"]}–{latest["end_frame"]}')
else:incidents.success("No alerts in scored frames.")
if ask_btn or report_btn:
    q="Prepare a concise incident report with event frame ranges, affected switches, observations and human review steps." if report_btn else question.strip()
    if not q:answerbox.warning("Enter a question.")
    else:
        try:
            with st.spinner("Generating grounded response…"):
                ai=ask(provider,key,model,endpoint,q,evidence)
            st.session_state.ai_answer={"question":q,"answer":ai}
        except Exception as e:answerbox.error(f"AI request failed ({type(e).__name__}). Check API model/key/quota.")
if "ai_answer" in st.session_state:
    answerbox.markdown(st.session_state.ai_answer["answer"])
elif not configured:answerbox.info("Configure your API in the sidebar. Vision results remain available without a key.")
else:answerbox.info("Ready. Ask about the completed recording or playlist.")
with detail:
    st.markdown("**Batch results**")
    st.dataframe(pd.DataFrame([{"Recording":r["recording"],"Frames":r["frames"],"Red":r["switch_counts"]["red"],"Green":r["switch_counts"]["green"],"Black":r["switch_counts"]["black"],"Motion alerts":r["anomaly_frames"],"Idle":r.get("idle_frames",0),"Unknown":r["unknown_frames"]} for r in batch["summaries"]]),hide_index=True,width="stretch")
    if events:st.dataframe(pd.DataFrame(events),hide_index=True,width="stretch")
    st.download_button("Download vision evidence (JSON)",json.dumps(evidence,indent=2),file_name="watchtower_evidence.json")
    if "ai_answer" in st.session_state:
        st.markdown(st.session_state.ai_answer["answer"]);st.download_button("Download AI report (PDF)",report_pdf(evidence,st.session_state.ai_answer),file_name="watchtower_report.pdf",mime="application/pdf")
