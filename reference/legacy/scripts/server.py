r"""
能量机关数据集 - 本地标注工具
--------------------------------
启动:  D:\envs\yolo\Scripts\python.exe server.py
然后浏览器打开 http://127.0.0.1:8710

标注内容:
    类别 0 = blade (发光扇叶，必标；一帧有几片亮就画几个)
    类别 1 = rune  (整个能量机关外接框，暂不需要)

输出: YOLO 格式 txt  ->  D:\datasets\energy_rune\labels\<同名>.txt
      每行: cls cx cy w h   (全部归一化到 0~1)
"""
import json, os, sys
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

import cv2
import numpy as np

ROOT = r"D:\datasets\energy_rune"
FRAMES = os.path.join(ROOT, "frames")
LABELS = os.path.join(ROOT, "labels")
PORT = 8710
ONLY_CLIPS = set()   # 非空时只列出这些片段号，如 {"13","14"}

os.makedirs(LABELS, exist_ok=True)


def find_ring_near(img, box, win=2.6):
    """在框附近找"发光的 LED 圆环"，返回其外接框（像素坐标）。

    用于画框时的自动吸附：让新标注天然对齐到发光环，而不是人工目测。
    条件：高亮高饱和掩膜上做 Hough，且环带内高亮像素填充率 >= 0.40。
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx1 = max(0, int(cx - bw * win / 2)); ry1 = max(0, int(cy - bh * win / 2))
    rx2 = min(W, int(cx + bw * win / 2)); ry2 = min(H, int(cy + bh * win / 2))
    if rx2 - rx1 < 40 or ry2 - ry1 < 40:
        return None
    patch = img[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    # 只认 LED 级别的高亮高饱和；阈值低了会锁到暗盘上的蚀刻圆纹
    m = ((v > 205) & (s > 135)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.GaussianBlur(m, (7, 7), 1.5)
    # 半径固定搜索 15~78 px。不能按画框大小推：画小了真实环会超上限被排除。
    rmin, rmax = 15, 78
    cs = cv2.HoughCircles(m, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rmin,
                          param1=90, param2=22, minRadius=rmin, maxRadius=rmax)
    if cs is None:
        return None
    ph, pw = m.shape
    best = None
    for x, y, r in np.round(cs[0]).astype(int):
        if not (r <= x < pw - r and r <= y < ph - r):
            continue
        yy, xx = np.ogrid[max(0, y - r):min(ph, y + r), max(0, x - r):min(pw, x + r)]
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        band = (d > r * 0.62) & (d < r * 1.02)
        if band.sum() == 0:
            continue
        vv = v[max(0, y - r):min(ph, y + r), max(0, x - r):min(pw, x + r)]
        fill = float((vv > 200)[band].mean())
        if fill < 0.38:
            continue
        gcx, gcy = x + rx1, y + ry1
        dist = np.hypot(gcx - cx, gcy - cy)
        if dist > max(bw, bh) * 1.3:
            continue
        score = fill - dist / (max(bw, bh) * 4)
        if best is None or score > best[0]:
            best = (score, gcx, gcy, r)
    if best is None:
        return None
    _, gcx, gcy, r = best
    return [gcx - r, gcy - r, gcx + r, gcy + r]


def list_frames():
    items = []
    only = ONLY_CLIPS  # 非空时只列出这些片段
    for n in sorted(os.listdir(FRAMES)):
        if not n.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base = os.path.splitext(n)[0]
        parts = base.split("_")
        clip = parts[1] if len(parts) > 1 else "?"
        if only and clip[1:] not in only:
            continue
        lp = os.path.join(LABELS, base + ".txt")
        nb, labeled = 0, False
        if os.path.exists(lp):
            with open(lp, "r", encoding="utf-8") as f:
                lines = [l for l in f.read().splitlines() if l.strip()]
            nb, labeled = len(lines), len(lines) > 0
        items.append({"name": n, "base": base, "clip": clip,
                      "frame": parts[2] if len(parts) > 2 else "?", "labeled": labeled, "nboxes": nb})
    return items


HTML = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>能量机关标注</title>
<style>
 html,body{margin:0;background:#15181d;color:#dfe4ea;font:14px/1.45 "Segoe UI",system-ui,sans-serif}
 #bar{display:flex;gap:14px;align-items:center;padding:9px 14px;background:#1e232b;border-bottom:1px solid #2c333d;position:sticky;top:0;z-index:5;flex-wrap:wrap}
 #bar b{color:#7dd3fc}
 .k{background:#2a313b;border:1px solid #39424f;border-radius:4px;padding:1px 6px;font-family:ui-monospace,monospace;font-size:12px;color:#a8b3c2}
 button{background:#2a313b;color:#dfe4ea;border:1px solid #39424f;border-radius:5px;padding:5px 11px;cursor:pointer;font-size:13px}
 button:hover{background:#354050}
 button.on{background:#1d4ed8;border-color:#2563eb;color:#fff}
 #wrap{display:flex;justify-content:center;padding:10px}
 canvas{max-width:100%;height:auto;cursor:crosshair;background:#000;border-radius:4px}
 #hint{padding:0 14px 16px;color:#8b98a8;font-size:12.5px;line-height:1.9}
 #hint code{background:#2a313b;padding:1px 5px;border-radius:3px;color:#c7d2de}
</style></head><body>
<div id="bar">
  <span>进度 <b id="prog">-/-</b></span>
  <span>已标 <b id="done">0</b></span>
  <span id="meta" style="color:#8b98a8"></span>
  <span style="flex:1"></span>
  <button id="c0" class="on" onclick="setCls(0)" style="border-color:#38bdf8">1 · 蓝方 blade</button>
  <button id="c1" onclick="setCls(1)" style="border-color:#ef4444">2 · 红方 blade</button>
  <button onclick="prevF()">← 上一张 (A)</button>
  <button onclick="nextF()">下一张 (D) →</button>
  <button onclick="nextUnlabeled()">下一个未标 (F)</button>
  <button onclick="copyPrev()">继承上帧 (C)</button>
  <button onclick="clearAll()">清空 (W)</button>
  <button onclick="save(true)">保存 (S)</button>
</div>
<div id="wrap"><canvas id="cv" width="1280" height="720"></canvas></div>
<div id="hint">
  拖拽画框 · 单击选中 · <code>Delete</code> 删除选中 · <code>W</code> 清空全部 · <code>1</code>/<code>2</code> 切换类别 ·
  <code>A</code>/<code>D</code> 翻页 · <code>C</code> 继承上一帧 · <code>S</code> 保存 · 切换图片时自动保存<br>
  <b style="color:#fbbf24">当前任务</b>: 标 <code>blade</code>，按队伍分两类——
  <b style="color:#38bdf8">蓝方</b>（1 键）/ <b style="color:#ef4444">红方</b>（2 键）。打开帧时会按片段自动切好颜色，一般不用手动切。
  一帧有几片亮就画几个框。<b style="color:#4ade80">画完会自动吸附到最近的发光环</b>（吸不上就保留你画的位置）。
</div>
<script>
let LIST=[], idx=0, boxes=[], cls=0, sel=-1, img=null, drag=null, dirty=false;
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
const W=1280, H=720;
const BLUE_CLIPS=new Set(['c01','c02','c04','c05','c10','c11','c13','c14']);

async function boot(){
  LIST = await (await fetch('/api/list')).json();
  let start = LIST.findIndex(x=>!x.labeled);
  idx = start<0?0:start;
  await loadFrame();
}
function cur(){return LIST[idx];}
function updBar(){
  document.getElementById('prog').textContent=(idx+1)+'/'+LIST.length;
  document.getElementById('done').textContent=LIST.filter(x=>x.labeled).length;
  const c=cur();
  document.getElementById('meta').textContent='clip '+c.clip+' · frame '+c.frame+(dirty?' · 未保存':'');
}
async function loadFrame(){
  const c=cur(); if(!c) return;
  boxes=[]; sel=-1; dirty=false;
  await new Promise(r=>{img=new Image(); img.onload=r; img.src='/frames/'+encodeURIComponent(c.name);});
  cv.width=img.naturalWidth; cv.height=img.naturalHeight;
  try{
    const r=await fetch('/api/label?base='+encodeURIComponent(c.base));
    const j=await r.json();
    boxes=j.boxes||[];
  }catch(e){}
  /* 按片段自动切换队伍颜色：蓝方片段默认 0，红方默认 1 */
  setCls(BLUE_CLIPS.has(c.clip)?0:1);
  render(); updBar();
}
function px(b){return {x:b.x*cv.width, y:b.y*cv.height, w:b.w*cv.width, h:b.h*cv.height};}
function render(){
  ctx.clearRect(0,0,cv.width,cv.height);
  if(img) ctx.drawImage(img,0,0);
  boxes.forEach((b,i)=>{
    const p=px(b);
    ctx.lineWidth = i===sel?3:2;
    ctx.strokeStyle = i===sel? '#fbbf24' : (b.c===0? '#38bdf8':'#ef4444');
    ctx.strokeRect(p.x,p.y,p.w,p.h);
    ctx.fillStyle = i===sel? '#fbbf24' : (b.c===0? '#38bdf8':'#ef4444');
    ctx.font='bold 18px ui-monospace,monospace';
    ctx.fillText((b.c===0?'blue':'red'), p.x+4, Math.max(18,p.y-6));
    if(i===sel){ctx.fillStyle='rgba(251,191,36,.18)';ctx.fillRect(p.x,p.y,p.w,p.h);}
  });
  if(drag){
    ctx.setLineDash([6,4]); ctx.lineWidth=2; ctx.strokeStyle='#f472b6';
    const x=Math.min(drag.x0,drag.x1), y=Math.min(drag.y0,drag.y1);
    ctx.strokeRect(x,y,Math.abs(drag.x1-drag.x0),Math.abs(drag.y1-drag.y0));
    ctx.setLineDash([]);
  }
}
function pos(e){
  const r=cv.getBoundingClientRect();
  return {x:(e.clientX-r.left)*cv.width/r.width, y:(e.clientY-r.top)*cv.height/r.height};
}
cv.addEventListener('mousedown',e=>{
  e.preventDefault();
  const p=pos(e);
  let hit=-1;
  for(let i=boxes.length-1;i>=0;i--){const b=px(boxes[i]);
    if(p.x>=b.x&&p.x<=b.x+b.w&&p.y>=b.y&&p.y<=b.y+b.h){hit=i;break;}}
  if(hit>=0){sel=hit;render();}
  else{drag={x0:p.x,y0:p.y,x1:p.x,y1:p.y};}
});
cv.addEventListener('mousemove',e=>{ if(!drag)return; const p=pos(e); drag.x1=p.x; drag.y1=p.y; render(); });
window.addEventListener('mouseup',e=>{
  if(!drag)return;
  const x=Math.min(drag.x0,drag.x1), y=Math.min(drag.y0,drag.y1);
  const w=Math.abs(drag.x1-drag.x0), h=Math.abs(drag.y1-drag.y0);
  if(w>8&&h>8){
    boxes.push({c:cls, x:x/cv.width, y:y/cv.height, w:w/cv.width, h:h/cv.height});
    sel=boxes.length-1; dirty=true;
  }
  drag=null; render(); updBar();
});
function setCls(c){cls=c;document.getElementById('c0').classList.toggle('on',c===0);document.getElementById('c1').classList.toggle('on',c===1);}
async function save(force){
  const c=cur(); if(!c) return;
  const payload={base:c.base, boxes:boxes};
  await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  c.labeled=boxes.length>0; c.nboxes=boxes.length; dirty=false; updBar();
  if(force) flash();
}
function flash(){document.getElementById('prog').style.color='#4ade80';setTimeout(()=>document.getElementById('prog').style.color='',400);}
async function nextF(){ await save(); if(idx<LIST.length-1){idx++; await loadFrame();} }
async function prevF(){ await save(); if(idx>0){idx--; await loadFrame();} }
async function nextUnlabeled(){
  await save();
  for(let k=idx+1;k<LIST.length;k++) if(!LIST[k].labeled){idx=k;await loadFrame();return;}
  for(let k=0;k<=idx;k++) if(!LIST[k].labeled){idx=k;await loadFrame();return;}
}
async function copyPrev(){
  if(idx===0)return;
  const p=LIST[idx-1];
  const j=await (await fetch('/api/label?base='+encodeURIComponent(p.base))).json();
  if(j.boxes&&j.boxes.length){boxes=j.boxes.map(b=>({...b}));sel=-1;dirty=true;render();updBar();}
}
function clearAll(){boxes=[];sel=-1;dirty=true;render();updBar();}
document.addEventListener('keydown',e=>{
  if(e.key==='1')setCls(0); else if(e.key==='2')setCls(1);
  else if(e.key==='a'||e.key==='A'||e.key==='ArrowLeft')prevF();
  else if(e.key==='d'||e.key==='D'||e.key==='ArrowRight')nextF();
  else if(e.key==='f'||e.key==='F')nextUnlabeled();
  else if(e.key==='c'||e.key==='C')copyPrev();
  else if(e.key==='w'||e.key==='W')clearAll();
  else if(e.key==='s'||e.key==='S')save(true);
  else if(e.key==='Delete'||e.key==='Backspace'){if(sel>=0){boxes.splice(sel,1);sel=-1;dirty=true;render();updBar();}}
  else return;
  if(['ArrowLeft','ArrowRight','Backspace'].includes(e.key))e.preventDefault();
});
boot();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/":
            return self._send(200, HTML, "text/html; charset=utf-8")
        if p == "/api/list":
            return self._send(200, json.dumps(list_frames(), ensure_ascii=False))
        if p == "/api/label":
            base = parse_qs(u.query).get("base", [""])[0]
            fp = os.path.join(LABELS, base + ".txt")
            out = []
            if os.path.exists(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    for line in f:
                        t = line.split()
                        if len(t) == 5:
                            out.append({"c": int(t[0]), "x": float(t[1]), "y": float(t[2]),
                                        "w": float(t[3]), "h": float(t[4])})
            return self._send(200, json.dumps({"boxes": out}))
        if p.startswith("/frames/"):
            name = unquote(p[len("/frames/"):])
            fp = os.path.join(FRAMES, name)
            if os.path.exists(fp) and os.path.isfile(fp):
                with open(fp, "rb") as f:
                    return self._send(200, f.read(), "image/jpeg")
            return self._send(404, b"not found", "text/plain")
        return self._send(404, b"404", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        if path == "/api/snap":
            base = data["base"]
            box = data["box"]  # 归一化 [x, y, w, h]
            fp = os.path.join(FRAMES, base + ".jpg")
            img = cv2.imread(fp)
            if img is None:
                return self._send(200, json.dumps({"box": box, "snapped": False}))
            H, W = img.shape[:2]
            px = [box[0] * W, box[1] * H, (box[0] + box[2]) * W, (box[1] + box[3]) * H]
            rb = find_ring_near(img, px)
            if rb is None:
                return self._send(200, json.dumps({"box": box, "snapped": False}))
            nb = [rb[0] / W, rb[1] / H, (rb[2] - rb[0]) / W, (rb[3] - rb[1]) / H]
            return self._send(200, json.dumps({"box": nb, "snapped": True}))

        if path != "/api/label":
            return self._send(404, b"404", "text/plain")
        base = data["base"]
        boxes = data.get("boxes", [])
        fp = os.path.join(LABELS, base + ".txt")
        with open(fp, "w", encoding="utf-8") as f:
            for b in boxes:
                f.write(f"{b['c']} {b['x']:.6f} {b['y']:.6f} {b['w']:.6f} {b['h']:.6f}\n")
        return self._send(200, json.dumps({"ok": True, "n": len(boxes)}))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=FRAMES, help="图片目录")
    ap.add_argument("--labels", default=LABELS, help="标注输出目录")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--only-clips", default="", help="只列这些片段，逗号分隔，如 13,14")
    a = ap.parse_args()
    FRAMES = a.frames
    LABELS = a.labels
    PORT = a.port
    ONLY_CLIPS = {x.strip() for x in a.only_clips.split(",") if x.strip()}
    os.makedirs(LABELS, exist_ok=True)

    n = len(list_frames())
    print(f"frames : {n}")
    print(f"dir    : {FRAMES}")
    print(f"labels : {LABELS}")
    print(f"open   : http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
