#!/usr/bin/env python3
"""Inspect YOLO annotations without installing any packages."""
import argparse
import html
import webbrowser
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "switch-detection"
NAMES = {0: "red", 1: "green", 2: "black"}
COLORS = {0: "#ff4747", 1: "#35ff79", 2: "#f9c74f"}

def build_gallery(dataset):
    dataset = Path(dataset).resolve()
    cards = []
    for split in ("train", "val", "test"):
        for path in sorted((dataset / "images" / split).glob("*.jpg")):
            label = dataset / "labels" / split / (path.stem + ".txt")
            if not label.exists():
                raise FileNotFoundError(label)
            boxes = []
            classes = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                cid, x, y, w, h = line.split()
                cid = int(cid)
                x, y, w, h = map(float, (x, y, w, h))
                name = NAMES[cid]
                color = COLORS[cid]
                classes.append(name)
                boxes.append(f'<div class="box" style="left:{100*(x-w/2):.5f}%;top:{100*(y-h/2):.5f}%;width:{100*w:.5f}%;height:{100*h:.5f}%;--color:{color}"><span>{name}</span></div>')
            boxes = "".join(boxes)
            cards.append(f'<article data-split="{split}" data-class="{" ".join(classes)}"><div class="photo"><img loading="lazy" src="{html.escape(path.as_uri(), quote=True)}" alt="{html.escape(path.name)}">{boxes}</div><div class="caption">{html.escape(path.name)}<br>{split} · {html.escape(", ".join(classes) or "No object")}</div></article>')
    if not cards:
        raise ValueError(f"No images found in {dataset}")
    page = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Factory Watchtower — Annotation Viewer</title><style>
    *{box-sizing:border-box}body{margin:0;background:#101827;color:#eef2ff;font:15px system-ui}header{position:sticky;top:0;padding:16px 24px;background:#1c293c;z-index:5;display:flex;align-items:center;gap:16px;flex-wrap:wrap}h1{font-size:22px;margin:0}select,button{font:inherit;padding:7px 10px;border-radius:6px;color:#eef2ff;background:#35445a;border:1px solid #64748b}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;padding:20px}article{background:#203047;border-radius:9px;overflow:hidden}article[hidden]{display:none}.photo{position:relative;width:100%;aspect-ratio:1/1}.photo img{display:block;width:100%;height:100%;object-fit:contain}.box{position:absolute;border:2px solid var(--color);pointer-events:none}.box span{position:absolute;bottom:100%;left:-2px;background:var(--color);color:#101827;padding:1px 4px;font-weight:700;font-size:12px}.caption{padding:8px 10px;overflow-wrap:anywhere;font-size:12px}.no-boxes .box{display:none}
    </style></head><body><header><h1>Factory Watchtower | Annotations</h1><label>Split <select id="split"><option value="">All</option><option>train</option><option>val</option><option>test</option></select></label><label>Class <select id="color"><option value="">All</option><option>red</option><option>green</option><option>black</option></select></label><button id="toggle">Hide boxes</button><span id="count"></span></header><main>"""+"".join(cards)+"""</main><script>
    const s=document.getElementById('split'), c=document.getElementById('color'), items=[...document.querySelectorAll('article')];function filter(){let n=0;for(const a of items){const show=(!s.value||a.dataset.split===s.value)&&(!c.value||a.dataset.class.split(' ').includes(c.value));a.hidden=!show;if(show)n++}document.getElementById('count').textContent=n+' images'}s.onchange=c.onchange=filter;document.getElementById('toggle').onclick=function(){const state=document.body.classList.toggle('no-boxes');this.textContent=state?'Show boxes':'Hide boxes'};filter();
    </script></body></html>"""
    output = dataset / "annotation_viewer.html"
    output.write_text(page, encoding="utf-8")
    return output, len(cards)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    path, count = build_gallery(args.dataset)
    print(f"Loaded {count} annotated images: {path}")
    if not args.no_open:
        webbrowser.open(path.as_uri())
