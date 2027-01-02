"""Generate an operational report from a bounded evidence snapshot."""
from io import BytesIO
from html import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from datetime import datetime, timezone

def pdf(ev,answer=''):
    b=BytesIO();ss=getSampleStyleSheet()
    ss.add(ParagraphStyle(name='Section',fontName='Helvetica-Bold',fontSize=13,leading=18,textColor=colors.HexColor('#167C80'),spaceBefore=13,spaceAfter=7))
    def p(s,style='BodyText'):return Paragraph(escape(str(s)).replace('\n','<br/>'),ss[style])
    m=ev['monitoring'];c=m.get('counts',{})
    story=[p('Factory Watchtower','Title'),p('Industrial monitoring | Incident report','Heading2'),
           p('Exported '+datetime.now(timezone.utc).strftime('%d %b %Y %H:%M UTC')),
           p(f"Source: {m.get('source','-')} ({m.get('mode','-')}); session: {m.get('session','-')}"),
           p('Operational summary','Section')]
    rows=[['Metric','Observed value'],['Analyzed frames',m.get('frames',0)],['Unique tracked IDs',m.get('tracks',0)],
          ['Red / Green / Black',f"{c.get('red',0)} / {c.get('green',0)} / {c.get('black',0)}"],
          ['State coverage',f"{m.get('coverage',0):.1f}%"],['Analyzed abnormal time',f"{m.get('downtime_seconds',0):.2f} s"],
          ['Dropped frames / reconnects',f"{m.get('dropped',0)} / {m.get('reconnects',0)}"]]
    t=Table([[p(v) for v in r] for r in rows],colWidths=[235,225],repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#BDE9E5')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F5F9')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story+=[t,p('Incident history','Section')]
    for e in ev['incidents']:
        story+=[p(f"{e['id']} | {e['kind']} | {e['severity']} | {e['workflow']}","Heading3"),p(f"{e['start_seconds']:.2f}–{e['end_seconds']:.2f} s; tracks {e['tracks']}; colors {e['colors']}; peak score {e['peak']}; notes: {e['notes'] or 'None'}")]
    if not ev['incidents']:story.append(p('No saved confirmed incidents.'))
    if answer:story+=[p('Analyst output','Section'),p(answer)]
    story+=[p('Limitations','Section'),p(ev['limitations'])]
    SimpleDocTemplate(b,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=36,bottomMargin=40,title='Factory Watchtower incident report').build(story)
    return b.getvalue()
