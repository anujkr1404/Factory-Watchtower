"""Create a local, paginated PDF of the AI response and its vision evidence."""
from io import BytesIO
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import re
from reportlab.lib import colors
from reportlab.lib import pagesizes, styles
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
import matplotlib

FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("WatchSans", str(FONT / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("WatchSansBold", str(FONT / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("WatchSans", normal="WatchSans", bold="WatchSansBold")
NAVY = colors.HexColor("#172D4C")
TEAL = colors.HexColor("#126987")
MUTED = colors.HexColor("#516779")
S = styles.getSampleStyleSheet()
S.add(styles.ParagraphStyle(name="ReportTitle", fontName="WatchSansBold", fontSize=23, leading=29, textColor=NAVY, spaceAfter=8))
S.add(styles.ParagraphStyle(name="ReportHeading", fontName="WatchSansBold", fontSize=13, leading=18, textColor=TEAL, spaceBefore=12, spaceAfter=6, keepWithNext=True))
S.add(styles.ParagraphStyle(name="ReportBody", fontName="WatchSans", fontSize=9.5, leading=14, textColor=NAVY, spaceAfter=5, splitLongWords=True))
S.add(styles.ParagraphStyle(name="ReportSmall", parent=S["ReportBody"], fontSize=8, leading=11, textColor=MUTED))
S.add(styles.ParagraphStyle(name="TableCell", parent=S["ReportSmall"], textColor=NAVY, spaceAfter=0))
S.add(styles.ParagraphStyle(name="TableHead", parent=S["TableCell"], fontName="WatchSansBold", textColor=colors.white))

def para(text, style="ReportBody"):
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), S[style])

def ai_paragraphs(text):
    """Keep the complete text; render common Markdown headings and emphasis."""
    for line in str(text).splitlines():
        if not line.strip():
            yield Spacer(1, 4)
            continue
        line=line.strip()
        if line.startswith("#"):
            yield para(line.lstrip("#").strip(), "ReportHeading")
        else:
            safe=escape(line)
            safe=re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
            if safe.startswith(("- ", "* ")): safe="• "+safe[2:]
            yield Paragraph(safe,S["ReportBody"])

def table(headers, rows, widths):
    data=[[para(x,"TableHead") for x in headers]]+[[para(x,"TableCell") for x in row] for row in rows]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),TEAL),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EDF5F7")]),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7)]))
    return t

def _footer(canvas, doc):
    w,h=pagesizes.A4
    canvas.setStrokeColor(colors.HexColor("#D9E6EE"));canvas.line(42,39,w-42,39)
    canvas.setFont("WatchSans",8);canvas.setFillColor(MUTED)
    canvas.drawString(42,25,"Factory Watchtower  |  Recorded proof of concept")
    canvas.drawRightString(w-42,25,f"Page {doc.page}")

def report_pdf(evidence, ai_answer=None):
    stream=BytesIO()
    doc=SimpleDocTemplate(stream,pagesize=pagesizes.A4,rightMargin=42,leftMargin=42,topMargin=38,bottomMargin=50,title="Factory Watchtower - Incident report",author="Factory Watchtower")
    a=evidence.get("aggregate",{});c=evidence.get("switch_counts",{});recordings=evidence.get("recordings",[]);events=evidence.get("events",[])
    body=[para("Factory Watchtower", "ReportTitle"),para("Production monitoring | Incident report","ReportHeading"),
          para(f"Exported {datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')}  •  {evidence.get('scope','Recording')}","ReportSmall"),
          para(f"Completed recordings: {evidence.get('completed_recordings',0)} / {evidence.get('planned_recordings',0)}. Recorded demonstration, not a live factory feed."),
          para("Monitoring summary","ReportHeading")]
    body.append(table(["Total frames","Scored frames","Unscored","Abnormal frames","Incidents"],[[a.get("frames",0),a.get("scored_frames",0),a.get("unknown_frames",0),a.get("anomaly_frames",0),len(events)]],[100,100,94,110,98]))
    body.append(Spacer(1,8))
    body.append(table(["Red switches","Green switches","Black switches","Tracks"],[[c.get("red",0),c.get("green",0),c.get("black",0),a.get("unique_tracks",0)]],[125,125,125,127]))
    if ai_answer:
        body.append(para("AI analysis","ReportHeading"))
        body.append(para("Request: "+str(ai_answer.get("question","")),"ReportSmall"))
        body.extend(ai_paragraphs(ai_answer.get("answer","")))
    else:
        body.append(para("No AI analysis generated for this export.","ReportSmall"))
    body.append(para("Recording breakdown","ReportHeading"))
    rows=[]
    for r in recordings:
        rc=r.get("switch_counts",{})
        rows.append([r.get("recording",""),r.get("frames",0),rc.get("red",0),rc.get("green",0),rc.get("black",0),r.get("anomaly_frames",0),r.get("unknown_frames",0),f"{r.get('persistence_demo_seconds',1):g}s"])
    if rows:body.append(table(["Recording","Frames","Red","Green","Black","Abnormal","Unscored","Hold"],rows,[99,55,40,45,45,75,75,68]))
    if not events:body.extend([para("Incident evidence","ReportHeading"),para("No confirmed incidents in the analyzed evidence. Unscored frames are not verified normal.")])
    for i,e in enumerate(events,1):
        detail=f"Frames {e.get('start_frame','—')}–{e.get('end_frame','—')} (local frame index) | {e.get('frames','—')} frames"
        observed=", ".join(map(str,e.get("observed_colors",[]))) or "Not identified"
        tracks=", ".join(map(str,e.get("track_ids",[]))) or "Not identified"
        body.append(KeepTogether(([para("Incident evidence","ReportHeading")] if i==1 else [])+[para(f"{i}. {e.get('kind','Incident')} | {e.get('recording','')}","ReportHeading"),para(detail),para(f"Observed colors: {observed} | Track IDs: {tracks}"),para(f"Peak score: {e.get('peak_score','—')} | Velocity range: {e.get('min_velocity_px_per_frame','—')} to {e.get('max_velocity_px_per_frame','—')} px/frame","ReportSmall")]))
    body.append(para("Interpretation and limitations","ReportHeading"))
    body.append(para("Alerts represent model predictions and the configured persistence/color policy. Unscored frames are not verified normal. Physical root cause and production accuracy are not established. Human review is required before action.","ReportSmall"))
    doc.build(body,onFirstPage=_footer,onLaterPages=_footer)
    return stream.getvalue()
