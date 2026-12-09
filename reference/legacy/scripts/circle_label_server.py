"""
机关中心标注工具：每帧点 1 下（R 标志中心），可选 Shift+点击标一个扇叶中心。

    python scripts\circle_label_server.py --frames D:\datasets\energy_rune\frames2 ^
        --out D:\datasets\energy_rune\labels_center --port 8720 [--only-clips 01,04]

保存格式（每帧一个 txt，归一化坐标）：
    第一行: 机关中心  cx cy
    第二行: 扇叶中心  cx cy   （没标就省略）
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

FRAMES = r"D:\datasets\energy_rune\frames2"
OUT = r"D:\datasets\energy_rune\labels_center"
PORT = 8720
ONLY_CLIPS = set()

HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>机关中心标注</title>
<style>
html,body{margin:0;height:100%;background:#0b1120;color:#e2e8f0;
  font:13px/1.5 "Microsoft YaHei",system-ui,sans-serif;overflow:hidden}
#bar{display:flex;gap:8px;align-items:center;padding:8px 12px;background:#111c33;
  border-bottom:1px solid #1e293b;flex-wrap:wrap}
button{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;
  padding:5px 11px;cursor:pointer;font-size:13px}
button:hover{background:#334155}
button.on{background:#2563eb;border-color:#3b82f6}
#wrap{position:absolute;inset:44px 0 0 0;display:flex;align-items:center;justify-content:center}
canvas{max-width:100%;max-height:100%;cursor:crosshair;display:block}
.k{color:#94a3b8}
#prog{font-weight:600}
</style></head><body>
<div id="bar">
  <span id="prog">0/0</span>
  <span id="meta" style="color:#94a3b8"></span>
  <span style="flex:1"></span>
  <span class="k">左键=机关中心</span>
  <span class="k">Shift+左键=加一个扇叶中心(可多个)</span><span class="k">右键=删最后一个</span>
  <span class="k">Delete=清除</span>
  <button onclick="prevF()">← 上一张 (A)</button>
  <button onclick="nextF()">下一张 (D) →</button>
  <button onclick="nextEmpty()">下一个未标 (F)</button>
  <button onclick="clearAll()">清空 (W)</button>
  <button onclick="save(true)">保存 (S)</button>
</div>
<div id="wrap"><canvas id="cv"></canvas></div>
<script>
let LIST=[], idx=0, img=null, center=null, blades=[], dirty=false, CIRCLES={};
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');

async function boot(){
  LIST=await (await fetch('/api/list')).json();
  try{ CIRCLES=await (await fetch('/api/circles')).json(); }catch(e){}
  let s=LIST.findIndex(x=>!x.labeled);
  idx=s<0?0:s;
  await load(); 
}
function cur(){return LIST[idx];}
function upd(){
  document.getElementById('prog').textContent=(idx+1)+'/'+LIST.length;
  document.getElementById('meta').textContent='clip '+cur().clip+' · '+cur().frame+
    (dirty?' · 未保存':'')+(center?'':' · 未标圆心');
}
async function load(){
  const c=cur(); if(!c) return;
  center=null; blades=[]; dirty=false;
  await new Promise(r=>{img=new Image(); img.onload=r; img.src='/frames/'+encodeURIComponent(c.name);});
  cv.width=img.naturalWidth; cv.height=img.naturalHeight;
  try{
    const r=await fetch('/api/pt?base='+encodeURIComponent(c.base));
    const j=await r.json();
    if(j.center) center=j.center;
    if(j.blades && j.blades.length) blades=j.blades;
  }catch(e){}
  render(); upd();
}
function render(){
  ctx.clearRect(0,0,cv.width,cv.height);
  if(img) ctx.drawImage(img,0,0);
  if(center){
    const x=center[0]*cv.width, y=center[1]*cv.height;
    ctx.strokeStyle='#38bdf8'; ctx.lineWidth=2;
    ctx.beginPath(); ctx.arc(x,y,16,0,7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x-24,y); ctx.lineTo(x+24,y);
    ctx.moveTo(x,y-24); ctx.lineTo(x,y+24); ctx.stroke();
    ctx.fillStyle='#38bdf8'; ctx.font='bold 15px sans-serif';
    ctx.fillText('CENTER', x+20, y-20);
  }
  blades.forEach((bp, i)=>{
    const x=bp[0]*cv.width, y=bp[1]*cv.height;
    ctx.strokeStyle='#4ade80'; ctx.lineWidth=2;
    ctx.beginPath(); ctx.arc(x,y,12,0,7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x-18,y); ctx.lineTo(x+18,y);
    ctx.moveTo(x,y-18); ctx.lineTo(x,y+18); ctx.stroke();
    ctx.fillStyle='#4ade80'; ctx.font='bold 14px sans-serif';
    ctx.fillText('B'+(i+1), x+16, y-14);
  });
  const c0 = CIRCLES[cur().clip];
  const R0 = c0 ? c0.radius : null;
  if(center && R0){
    ctx.strokeStyle='rgba(252,211,77,.9)'; ctx.lineWidth=2;
    ctx.beginPath();
    ctx.arc(center[0]*cv.width, center[1]*cv.height, R0, 0, 7);
    ctx.stroke();
    ctx.fillStyle='rgba(252,211,77,.95)'; ctx.font='bold 14px sans-serif';
    ctx.fillText('R='+R0.toFixed(0)+'px', center[0]*cv.width+18, center[1]*cv.height+34);
  }
  if(center){
    blades.forEach(bp=>{
      ctx.strokeStyle='rgba(74,222,128,.7)'; ctx.lineWidth=1;
      ctx.beginPath();
      ctx.moveTo(center[0]*cv.width, center[1]*cv.height);
      ctx.lineTo(bp[0]*cv.width, bp[1]*cv.height);
      ctx.stroke();
    });
  }
}
function pos(e){
  const r=cv.getBoundingClientRect();
  return [(e.clientX-r.left)/r.width, (e.clientY-r.top)/r.height];
}
cv.addEventListener('mousedown', e=>{
  const [x,y]=pos(e);
  if(e.button===2){ blades.pop(); dirty=true; render(); upd(); return; }
  if(e.button!==0) return;
  if(e.shiftKey) blades.push([x,y]); else center=[x,y];
  dirty=true; render(); upd();
});
cv.addEventListener('contextmenu', e=>e.preventDefault());
async function save(manual){
  const c=cur(); if(!c) return;
  if(!center && !manual) return;
  await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({base:c.base, center:center, blades:blades})});
  c.labeled = !!center;
  dirty=false; upd();
}
async function nextF(){ await save(); if(idx<LIST.length-1){idx++; await load();} }
async function prevF(){ await save(); if(idx>0){idx--; await load();} }
async function nextEmpty(){
  await save();
  for(let k=idx+1;k<LIST.length;k++) if(!LIST[k].labeled){idx=k; await load(); return;}
  for(let k=0;k<=idx;k++) if(!LIST[k].labeled){idx=k; await load(); return;}
}
function clearAll(){ center=null; blades=[]; dirty=true; render(); upd(); }
window.addEventListener('keydown', e=>{
  if(e.target.tagName==='INPUT') return;
  if(e.key==='a'||e.key==='A'||e.key==='ArrowLeft'){prevF();}
  else if(e.key==='d'||e.key==='D'||e.key==='ArrowRight'){nextF();}
  else if(e.key==='f'||e.key==='F'){nextEmpty();}
  else if(e.key==='w'||e.key==='W'){clearAll();}
  else if(e.key==='s'||e.key==='S'){save(true);}
  else return;
  if(['ArrowLeft','ArrowRight'].includes(e.key)) e.preventDefault();
});
boot();
</script></body></html>"""


def list_frames():
    items = []
    for n in sorted(os.listdir(FRAMES)):
        if not n.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base = os.path.splitext(n)[0]
        parts = base.split("_")
        clip = parts[1] if len(parts) > 1 else "?"
        if ONLY_CLIPS and clip[1:] not in ONLY_CLIPS:
            continue
        lp = os.path.join(OUT, base + ".txt")
        items.append({"name": n, "base": base, "clip": clip, "frame": parts[2] if len(parts) > 2 else "",
                      "labeled": os.path.exists(lp) and os.path.getsize(lp) > 0})
    return items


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
        if u.path in ("/", "/index.html"):
            return self._send(200, HTML, "text/html; charset=utf-8")
        if u.path == "/api/list":
            return self._send(200, json.dumps(list_frames()))
        if u.path == "/api/circles":
            try:
                with open(r"D:\datasets\energy_rune\rune_circle_per_clip.json", encoding="utf-8") as f:
                    return self._send(200, f.read())
            except Exception:
                return self._send(200, "{}")
        if u.path == "/api/pt":
            base = parse_qs(u.query).get("base", [""])[0]
            p = os.path.join(OUT, base + ".txt")
            d = {"center": None, "blades": [], "flags": []}
            if os.path.exists(p):
                lines = [l.split() for l in open(p, encoding="utf-8").read().splitlines() if l.strip()]
                for i, ln in enumerate(lines):
                    if len(ln) >= 3 and ln[2] == "c":
                        d["center"] = [float(ln[0]), float(ln[1])]
                    elif len(ln) >= 3 and ln[2] == "b":
                        d["blades"].append([float(ln[0]), float(ln[1])])
                    elif i == 0:
                        d["center"] = [float(ln[0]), float(ln[1])]
                    else:
                        d["blades"].append([float(ln[0]), float(ln[1])])
            return self._send(200, json.dumps(d))
        if u.path.startswith("/frames/"):
            fn = unquote(u.path[len("/frames/"):])
            p = os.path.join(FRAMES, fn)
            if not os.path.exists(p):
                return self._send(404, b"404", "text/plain")
            with open(p, "rb") as f:
                return self._send(200, f.read(), "image/jpeg")
        return self._send(404, b"404", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        if urlparse(self.path).path != "/api/save":
            return self._send(404, b"404", "text/plain")
        base = data["base"]
        c = data.get("center")
        bs = data.get("blades") or []
        p = os.path.join(OUT, base + ".txt")
        if c is None and not bs:
            if os.path.exists(p):
                os.remove(p)
        else:
            with open(p, "w", encoding="utf-8") as f:
                if c is not None:
                    f.write(f"{c[0]:.6f} {c[1]:.6f} c\n")
                for b in bs:
                    f.write(f"{b[0]:.6f} {b[1]:.6f} b\n")
        return self._send(200, json.dumps({"ok": True}))


def main():
    global FRAMES, OUT, PORT, ONLY_CLIPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=FRAMES)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--only-clips", default="")
    a = ap.parse_args()
    FRAMES, OUT, PORT = a.frames, a.out, a.port
    ONLY_CLIPS = {x.strip() for x in a.only_clips.split(",") if x.strip()}
    os.makedirs(OUT, exist_ok=True)
    n = len(list_frames())
    print(f"标注服务 http://127.0.0.1:{PORT}   帧数 {n}   输出 {OUT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
