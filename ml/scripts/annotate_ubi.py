"""Разметка драк в UBI-Fights: локальная страница в браузере (видео + интервалы + горячие клавиши).

Правила разметки — docs/ubi_annotation_guide.md; зачем и как используется — reports/eval/FIGHT_UBI.md.
Видео и роли — data/splits/fight_ubi_roles.csv (scripts/ubi_split.py); размечаем видео с дракой.
Подсказка модели (F, оценка окон «весь кадр») показывается ТОЛЬКО для train: test и dev размечаются вслепую.

    python scripts/annotate_ubi.py            # -> http://127.0.0.1:8765
    python scripts/annotate_ubi.py --check 10 # проверка человеком: 10 случайных видео test (seed 0) ВСЛЕПУЮ —
                                              # разметка ассистента скрыта, пишется в ubi_fight_check_*.csv;
                                              # согласие — scripts/ubi_agreement.py

Сохраняет сразу при каждом «Сохранить»: data/annotations/ubi_fight_intervals.csv (video_id, start_s, end_s)
и data/annotations/ubi_fight_status.csv (video_id, role, status, n_intervals, note, annotator, updated);
annotator: human — в этом инструменте; assistant-0.5fps — разметка ассистентом по листам кадров (FIGHT_UBI.md).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training" / "fight"))

ROLES = ROOT / "data" / "splits" / "fight_ubi_roles.csv"
INTERVALS = ROOT / "data" / "annotations" / "ubi_fight_intervals.csv"
STATUS = ROOT / "data" / "annotations" / "ubi_fight_status.csv"
ORDER = {"test": 0, "dev": 1, "train": 2}
LOCK = threading.Lock()


class Store:
    def __init__(self, check: int = 0):
        global INTERVALS, STATUS
        rows = [r for r in csv.DictReader(ROLES.open(encoding="utf-8")) if r["label"] == "fight"]
        rows.sort(key=lambda r: (ORDER[r["role"]], int(r["video_id"].split("_")[1])))
        if check:                                                  # слепая проверка: своя выборка и свои файлы
            import random

            test = [r for r in rows if r["role"] == "test"]
            rows = sorted(random.Random(0).sample(test, min(check, len(test))),
                          key=lambda r: int(r["video_id"].split("_")[1]))
            INTERVALS = INTERVALS.with_name("ubi_fight_check_intervals.csv")
            STATUS = STATUS.with_name("ubi_fight_check_status.csv")
        self.videos = rows
        self.by_id = {r["video_id"]: r for r in rows}
        self.intervals: dict[str, list] = {}
        self.status: dict[str, dict] = {}
        if INTERVALS.exists():
            for r in csv.DictReader(INTERVALS.open(encoding="utf-8")):
                self.intervals.setdefault(r["video_id"], []).append([float(r["start_s"]), float(r["end_s"])])
        if STATUS.exists():
            self.status = {r["video_id"]: r for r in csv.DictReader(STATUS.open(encoding="utf-8"))}
        self._teacher = None
        self._hints: dict[str, dict] = {}

    def save(self, vid: str, intervals: list, status: str, note: str, annotator: str = "human") -> None:
        with LOCK:
            self.intervals[vid] = sorted([round(float(s), 2), round(float(e), 2)] for s, e in intervals)
            self.status[vid] = {"video_id": vid, "role": self.by_id[vid]["role"], "status": status,
                                "n_intervals": str(len(intervals)), "note": note, "annotator": annotator,
                                "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            INTERVALS.parent.mkdir(parents=True, exist_ok=True)
            tmp = INTERVALS.with_suffix(".tmp")
            with tmp.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["video_id", "start_s", "end_s"])
                for v in sorted(self.intervals):
                    for s, e in self.intervals[v]:
                        w.writerow([v, s, e])
            tmp.replace(INTERVALS)
            tmp = STATUS.with_suffix(".tmp")
            with tmp.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, ["video_id", "role", "status", "n_intervals", "note", "annotator", "updated"],
                                   restval="")
                w.writeheader()
                for v in sorted(self.status):
                    w.writerow(self.status[v])
            tmp.replace(STATUS)

    def hints(self, vid: str) -> dict | None:
        """Оценки F по окнам (только train): кривая + предложенные интервалы (оценка >= 0.5, щели <= 3 с)."""
        if self.by_id[vid]["role"] != "train" or "check" in STATUS.name:
            return None
        if vid not in self._hints:
            from ubi_sets import teacher
            from ubi_windows import OUT

            self._teacher = self._teacher or teacher()
            d = np.load(OUT / f"{vid}.npz")
            t, s = d["t"].astype(float), self._teacher(d["x"]).astype(float) if len(d["x"]) else np.zeros(0)
            sug, cur = [], None
            for ti, si in zip(t, s):
                if si >= 0.5:
                    if cur and ti - 2 - cur[1] <= 3:
                        cur[1] = ti
                    else:
                        cur = [max(0.0, ti - 2), ti]
                        sug.append(cur)
            self._hints[vid] = {"t": [round(x, 2) for x in t], "s": [round(x, 3) for x in s],
                                "suggest": [[round(a, 1), round(b, 1)] for a, b in sug]}
        return self._hints[vid]


STORE: Store


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            b = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/api/list":
            self._json([{"id": r["video_id"], "role": r["role"],
                         "status": STORE.status.get(r["video_id"], {}).get("status", "")} for r in STORE.videos])
        elif self.path.startswith("/api/video/"):
            vid = self.path.rsplit("/", 1)[1]
            if vid not in STORE.by_id:
                return self._json({"error": "нет видео"}, 404)
            st = STORE.status.get(vid, {})
            self._json({"id": vid, "role": STORE.by_id[vid]["role"], "intervals": STORE.intervals.get(vid, []),
                        "status": st.get("status", ""), "note": st.get("note", ""), "hints": STORE.hints(vid)})
        elif self.path.startswith("/video/"):
            self._video(self.path.rsplit("/", 1)[1])
        else:
            self.send_error(404)

    def _video(self, vid):
        r = STORE.by_id.get(vid)
        if r is None:
            return self.send_error(404)
        path = ROOT / r["file"]
        size = path.stat().st_size
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        start, end = 0, size - 1
        if m:
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        try:
            with path.open("rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass                                                   # браузер оборвал запрос при перемотке

    def do_POST(self):
        if self.path != "/api/save":
            return self.send_error(404)
        d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
        vid, iv, st = d.get("id"), d.get("intervals", []), d.get("status", "")
        if vid not in STORE.by_id or st not in ("done", "no_fight", "unclear"):
            return self._json({"error": "неверные данные"}, 400)
        if st == "done" and (not iv or any(e is None or s is None or e <= s for s, e in iv)):
            return self._json({"error": "у каждого интервала нужны начало < конец"}, 400)
        STORE.save(vid, iv if st == "done" else [], st, d.get("note", ""))
        self._json({"ok": True})


PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Разметка драк UBI</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;display:flex;height:100vh;background:#f6f6f6}
#side{width:260px;overflow:auto;border-right:1px solid #ccc;background:#fff;font-size:13px}
#side .h{padding:8px;font-weight:600;border-bottom:1px solid #ddd;position:sticky;top:0;background:#fff}
.it{padding:3px 8px;cursor:pointer;display:flex;justify-content:space-between}
.it:hover{background:#eef}.it.cur{background:#dde4ff;font-weight:600}
.done{color:#1a7f37}.no_fight{color:#888}.unclear{color:#b35900}
#main{flex:1;padding:10px 16px;overflow:auto}
video{width:100%;max-height:62vh;background:#000}
canvas{width:100%;height:70px;display:block;margin-top:4px;cursor:pointer;background:#fff;border:1px solid #ccc}
.row{margin:8px 0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button{padding:5px 10px;cursor:pointer}
.iv{display:inline-flex;gap:4px;align-items:center;background:#e7f6ea;border:1px solid #9bd3a6;padding:2px 6px;border-radius:4px}
.iv input{width:62px}
#msg{color:#b00;font-weight:600}
.tag{padding:1px 6px;border-radius:3px;color:#fff;font-size:12px}
.test{background:#c0392b}.dev{background:#8e44ad}.train{background:#2471a3}
small{color:#555}
</style></head><body>
<div id="side"><div class="h" id="prog"></div><div id="list"></div></div>
<div id="main">
 <div class="row"><b id="title"></b> <span id="role" class="tag"></span> <span id="time"></span>
   <span>скорость: <b id="spd">1</b>×</span></div>
 <video id="v" controls preload="auto"></video>
 <canvas id="tl" width="1200" height="70"></canvas>
 <div class="row" id="ivs"></div>
 <div class="row">
  <button onclick="setS()">S — начало</button><button onclick="setE()">E — конец</button>
  <button onclick="toEnd()">T — до конца</button><button onclick="delLast()">⌫ удалить последний</button>
  <button onclick="addSug()" id="sugb" style="display:none">взять подсказки модели</button>
 </div>
 <div class="row">
  статус: <b id="st"></b>
  <button onclick="save('done')">Enter — сохранить (драка)</button>
  <button onclick="save('no_fight')">N — драки нет</button>
  <button onclick="save('unclear')">U — не разобрать</button>
  <span id="msg"></span>
 </div>
 <small>Пробел — пауза; ←/→ ±1 с, Shift ±5 с; 1/2/4 — скорость. Правила: docs/ubi_annotation_guide.md.
 Драка = намеренное физическое насилие; от первого удара до последнего; перерыв &gt; 5 с — новый интервал;
 «последствия» (стоят над лежащим) — не драка.</small>
</div>
<script>
let L=[],cur=-1,D=null,iv=[],v=document.getElementById('v'),tl=document.getElementById('tl');
const fmt=t=>t==null?'…':(Math.floor(t/60)+':'+(t%60).toFixed(1).padStart(4,'0'));
async function load(){L=await (await fetch('/api/list')).json();renderList();
 let i=L.findIndex(x=>!x.status);openVid(i<0?0:i);}
function renderList(){const c={};for(const x of L){c[x.role]=c[x.role]||[0,0];c[x.role][1]++;if(x.status)c[x.role][0]++;}
 document.getElementById('prog').innerHTML=['test','dev','train'].map(r=>`${r}: ${c[r]?c[r][0]:0}/${c[r]?c[r][1]:0}`).join(' · ');
 document.getElementById('list').innerHTML=L.map((x,i)=>`<div class="it ${i==cur?'cur':''}" onclick="openVid(${i})">
  <span>${x.id.replace('ubi-','')}</span><span><span class="tag ${x.role}">${x.role}</span>
  <span class="${x.status}">${x.status||''}</span></span></div>`).join('');}
async function openVid(i){cur=i;D=await (await fetch('/api/video/'+L[i].id)).json();iv=D.intervals.map(x=>x.slice());
 v.src='/video/'+D.id;v.playbackRate=1;document.getElementById('spd').textContent=1;
 document.getElementById('title').textContent=D.id;const r=document.getElementById('role');r.textContent=D.role;r.className='tag '+D.role;
 document.getElementById('st').textContent=D.status||'—';document.getElementById('msg').textContent='';
 document.getElementById('sugb').style.display=D.hints&&D.hints.suggest.length?'':'none';renderIv();renderList();}
function renderIv(){document.getElementById('ivs').innerHTML=iv.length?iv.map((x,k)=>`<span class="iv">#${k+1}
 <input value="${x[0]==null?'':x[0].toFixed(1)}" onchange="iv[${k}][0]=parseFloat(this.value);draw()"> –
 <input value="${x[1]==null?'':x[1].toFixed(1)}" onchange="iv[${k}][1]=parseFloat(this.value);draw()"> с
 <button onclick="iv.splice(${k},1);renderIv()">×</button></span>`).join(''):'<small>интервалов нет — S начало, E конец</small>';draw();}
function draw(){const c=tl.getContext('2d'),W=tl.width,H=tl.height,d=v.duration||1;c.clearRect(0,0,W,H);
 if(D&&D.hints){c.strokeStyle='#999';c.beginPath();D.hints.t.forEach((t,k)=>{const x=t/d*W,y=H-4-D.hints.s[k]*(H-8);k?c.lineTo(x,y):c.moveTo(x,y)});c.stroke();
  c.strokeStyle='#ddd';c.beginPath();c.moveTo(0,H-4-0.5*(H-8));c.lineTo(W,H-4-0.5*(H-8));c.stroke();}
 for(const [s,e] of iv){if(s==null)continue;const x0=s/d*W,x1=(e==null?v.currentTime:e)/d*W;
  c.fillStyle=e==null?'rgba(255,165,0,.45)':'rgba(30,160,60,.45)';c.fillRect(x0,0,Math.max(2,x1-x0),H);}
 c.fillStyle='#d00';c.fillRect(v.currentTime/d*W-1,0,2,H);
 document.getElementById('time').textContent=fmt(v.currentTime)+' / '+fmt(v.duration||0);}
tl.onclick=e=>{const r=tl.getBoundingClientRect();v.currentTime=(e.clientX-r.left)/r.width*(v.duration||0);};
v.ontimeupdate=draw;v.onloadedmetadata=draw;setInterval(()=>{if(!v.paused)draw()},100);
function setS(){iv.push([+v.currentTime.toFixed(1),null]);renderIv();}
function setE(){const o=iv.find(x=>x[1]==null);if(o)o[1]=+v.currentTime.toFixed(1);else if(iv.length)iv[iv.length-1][1]=+v.currentTime.toFixed(1);renderIv();}
function toEnd(){const o=iv.find(x=>x[1]==null)||iv[iv.length-1];if(o)o[1]=+v.duration.toFixed(1);renderIv();}
function delLast(){iv.pop();renderIv();}
function addSug(){for(const s of D.hints.suggest)iv.push(s.slice());renderIv();}
async function save(st){let note='';if(st=='unclear'){note=prompt('Что не разобрать? (темно / за кадром / ...)')||'';}
 if(st=='done'&&(!iv.length||iv.some(x=>x[0]==null||x[1]==null||!(x[1]>x[0])))){document.getElementById('msg').textContent='у каждого интервала нужны начало < конец';return;}
 const r=await fetch('/api/save',{method:'POST',body:JSON.stringify({id:D.id,intervals:iv,status:st,note})});
 const j=await r.json();if(!j.ok){document.getElementById('msg').textContent=j.error;return;}
 L[cur].status=st;let n=L.findIndex((x,i)=>i>cur&&!x.status);if(n<0)n=L.findIndex(x=>!x.status);
 if(n<0){renderList();document.getElementById('msg').textContent='всё размечено 🎉';return;}openVid(n);}
document.onkeydown=e=>{if(e.target.tagName=='INPUT')return;const k=e.key;
 if(k==' '){e.preventDefault();v.paused?v.play():v.pause();}
 else if(k=='ArrowRight'){e.preventDefault();v.currentTime+=e.shiftKey?5:1;}
 else if(k=='ArrowLeft'){e.preventDefault();v.currentTime-=e.shiftKey?5:1;}
 else if(k=='1'||k=='2'||k=='4'){v.playbackRate=+k;document.getElementById('spd').textContent=k;}
 else if(k=='s'||k=='S'||k=='ы'||k=='Ы')setS();else if(k=='e'||k=='E'||k=='у'||k=='У')setE();
 else if(k=='t'||k=='T'||k=='е'||k=='Е')toEnd();else if(k=='Backspace'){e.preventDefault();delLast();}
 else if(k=='Enter')save('done');else if(k=='n'||k=='N'||k=='т'||k=='Т')save('no_fight');
 else if(k=='u'||k=='U'||k=='г'||k=='Г')save('unclear');};
load();
</script></body></html>"""


def main() -> None:
    global STORE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--check", type=int, default=0, help="слепая проверка: N случайных видео test")
    args = ap.parse_args()
    STORE = Store(args.check)
    done = sum(1 for v in STORE.videos if v["video_id"] in STORE.status)
    print(f"видео с дракой: {len(STORE.videos)}, размечено {done}. Открой http://127.0.0.1:{args.port}  (Ctrl+C — выход)",
          flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
