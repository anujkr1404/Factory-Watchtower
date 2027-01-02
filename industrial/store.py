"""Persistent, local production observations. No credentials are stored."""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3, json, uuid

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

class Store:
    def __init__(self, directory):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True)
        self.evidence = self.path / 'evidence'
        self.evidence.mkdir(exist_ok=True)
        self.db = self.path / 'watchtower.sqlite3'
        with self.connect() as c:
            c.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sessions(
              id TEXT PRIMARY KEY, source TEXT, mode TEXT, started TEXT,
              ended TEXT, status TEXT, metrics TEXT);
            CREATE TABLE IF NOT EXISTS incidents(
              id TEXT PRIMARY KEY, session TEXT, kind TEXT, severity TEXT,
              start_seconds REAL, end_seconds REAL, observed_end INTEGER DEFAULT 0,
              peak REAL, tracks TEXT, colors TEXT, snapshot TEXT,
              workflow TEXT DEFAULT 'Open', notes TEXT DEFAULT '', created TEXT,
              FOREIGN KEY(session) REFERENCES sessions(id));
            """)
            c.execute("UPDATE sessions SET status='Interrupted', ended=? WHERE status='Running'", (now(),))
    @contextmanager
    def connect(self):
        c=sqlite3.connect(self.db, timeout=10)
        c.row_factory=sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()
    def start(self, source, mode):
        sid=uuid.uuid4().hex[:12]
        with self.connect() as c:
            c.execute("INSERT INTO sessions VALUES(?,?,?,?,?,?,?)", (sid,source,mode,now(),None,'Running','{}'))
        return sid
    def save(self,sid,metrics,status='Running'):
        with self.connect() as c:
            c.execute("UPDATE sessions SET metrics=?,status=?,ended=? WHERE id=?",
                      (json.dumps(metrics,allow_nan=False),status,None if status=='Running' else now(),sid))
    def incident(self,sid,kind,seconds,score,tracks,colors,jpg):
        iid=uuid.uuid4().hex[:12]; fname=iid+'.jpg'
        if jpg: (self.evidence/fname).write_bytes(jpg)
        with self.connect() as c:
            c.execute("""INSERT INTO incidents(id,session,kind,severity,start_seconds,end_seconds,peak,tracks,colors,snapshot,created)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                      (iid,sid,kind,'High' if kind=='Motion anomaly' else 'Medium',seconds,seconds,score,
                       json.dumps(sorted(tracks)),json.dumps(sorted(colors)),fname if jpg else None,now()))
        return iid
    def update_incident(self,iid,seconds,score,tracks,colors,ended=False):
        with self.connect() as c:
            c.execute("UPDATE incidents SET end_seconds=?,peak=?,tracks=?,colors=?,observed_end=? WHERE id=?",
                      (seconds,score,json.dumps(sorted(tracks)),json.dumps(sorted(colors)),int(ended),iid))
    def action(self,iid,workflow,notes):
        if workflow not in ('Open','Acknowledged','Resolved'): raise ValueError('Invalid status')
        with self.connect() as c:
            c.execute('UPDATE incidents SET workflow=?, notes=? WHERE id=?',(workflow,str(notes)[:2000],iid))
    def sessions(self,limit=200):
        with self.connect() as c: rows=c.execute("SELECT * FROM sessions ORDER BY started DESC LIMIT ?",(limit,)).fetchall()
        return [{**dict(r),'metrics':json.loads(r['metrics'])} for r in rows]
    def incidents(self,sid=None,limit=300):
        with self.connect() as c:
            rows=(c.execute("SELECT * FROM incidents WHERE session=? ORDER BY start_seconds DESC LIMIT ?",(sid,limit)) if sid else
                  c.execute("SELECT * FROM incidents ORDER BY created DESC LIMIT ?",(limit,))).fetchall()
        return [{**dict(r),'tracks':json.loads(r['tracks']),'colors':json.loads(r['colors'])} for r in rows]
    def snapshot(self,iid):
        if not iid or not iid.isalnum(): return None
        p=self.evidence/(iid+'.jpg')
        return p if p.is_file() else None
    def prune_snapshots(self,days=7):
        import time
        cutoff=time.time()-days*86400
        removed=0
        for p in self.evidence.glob('*.jpg'):
            if p.stat().st_mtime < cutoff:
                p.unlink();removed+=1
        return removed
