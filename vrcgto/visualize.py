"""HTML visualizers for recorded matches -- the visual model of the tests.
Zero dependencies; everything works from file:// (match data ships as .js
files loaded by script tag, so no fetch/CORS issues).

Usage:
  python -m vrcgto.visualize                       # match explorer app ->
                                                   # viz/app.html (menu of
                                                   # all 64 examples, field,
                                                   # per-robot action lists)
  python -m vrcgto.visualize CFG RED BLUE          # one standalone replay
  python -m vrcgto.visualize CFG RED BLUE --mirror # C and mirror(C) synced
                                                   # side by side (the
                                                   # antisymmetry test, live)
"""
import argparse
import json
import os
import time

from .record import record_match
from .configs import CONFIGS
from .strategies import STRATEGIES

# ---------------------------------------------------------------- field JS
# Shared canvas renderer (single field). Expects: ctx g, frame fr,
# alliances array. Pure functions of arguments -> reused by both templates.
FIELD_JS = r'''
const S = 4, FW = 144 * S;
const RED = "#e05555", BLUE = "#5b8dee", GOLD = "#c9a227";
function px(x){ return (x + 72) * S; }
// matches the match-video orientation: negative/audience side at the top,
// positive corners at the bottom
function py(y){ return (y + 72) * S; }
function ringColor(c){ return c === "R" ? RED : BLUE; }
const F_CORNERS = [[-72,-72,2],[72,-72,2],[-72,72,1],[72,72,1]];
const F_STAKES = {red:[-72,0,1,0], blue:[72,0,-1,0],
                  n_bottom:[0,-72,0,1], n_top:[0,72,0,-1]};

function drawStack(g, x, y, ux, uy, str, top3){
  for (let i = 0; i < str.length; i++){
    const cx = px(x + ux * 5 * (i + 1)), cy = py(y + uy * 5 * (i + 1));
    g.beginPath();
    g.arc(cx, cy, (top3 && i === str.length - 1) ? 5.5 : 4, 0, 7);
    g.fillStyle = ringColor(str[i]); g.fill();
    g.strokeStyle = "#222"; g.stroke();
  }
}

function drawField(g, fr, alliances){
  g.clearRect(0, 0, FW, FW);
  F_CORNERS.forEach(function(c){
    const sx = c[0] < 0 ? 1 : -1, sy = c[1] < 0 ? 1 : -1;
    g.beginPath();
    g.moveTo(px(c[0]), py(c[1]));
    g.lineTo(px(c[0] + sx * 21), py(c[1]));
    g.lineTo(px(c[0]), py(c[1] + sy * 21));
    g.closePath();
    g.fillStyle = c[2] === 1 ? "rgba(90,200,120,.30)" : "rgba(210,90,90,.30)";
    g.fill();
    g.fillStyle = c[2] === 1 ? "#9fd9af" : "#df9f9f";
    g.font = "bold 14px sans-serif";
    g.fillText(c[2] === 1 ? "+" : "-",
               px(c[0] + sx * 7) - 4, py(c[1] + sy * 7) + 5);
  });
  g.strokeStyle = "#8a93a0"; g.lineWidth = 2;
  g.strokeRect(px(-24), py(-24), 48 * S, 48 * S);
  g.setLineDash([6, 6]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(px(0), 0); g.lineTo(px(0), FW); g.stroke();
  g.setLineDash([]);
  for (const name in F_STAKES){
    const st = F_STAKES[name];
    g.fillStyle = name === "red" ? RED : (name === "blue" ? BLUE : "#b8b173");
    g.fillRect(px(st[0]) - 5, py(st[1]) - 5, 10, 10);
    drawStack(g, st[0], st[1], st[2], st[3], fr.st[name] || "", true);
  }
  if ((fr.st.high || "").length){
    g.beginPath(); g.arc(px(0), py(0), 8, 0, 7);
    g.fillStyle = ringColor(fr.st.high[0]); g.fill();
    g.strokeStyle = "#fff"; g.lineWidth = 2; g.stroke();
  } else {
    g.beginPath(); g.arc(px(0), py(0), 3, 0, 7);
    g.fillStyle = "#b8b173"; g.fill();
  }
  fr.gl.forEach(function(G){
    if (G[2] >= 0){
      const R = fr.rb[G[2]];
      g.beginPath(); g.moveTo(px(G[0]), py(G[1]));
      g.lineTo(px(R[0]), py(R[1]));
      g.strokeStyle = "rgba(220,220,220,.45)"; g.lineWidth = 2; g.stroke();
    }
  });
  fr.gl.forEach(function(G, i){
    g.beginPath(); g.arc(px(G[0]), py(G[1]), 5 * S, 0, 7);
    g.fillStyle = GOLD; g.fill();
    g.lineWidth = 3;
    g.strokeStyle = G[3] === 1 ? "#6dd587" : (G[3] === 2 ? "#e07a7a" : "#6b5d16");
    g.stroke();
    g.fillStyle = "#1c1809"; g.font = "bold 11px sans-serif";
    g.fillText("G" + (i + 1), px(G[0]) - 8, py(G[1]) + 4);
    drawStack(g, G[0], G[1], 0, 1, G[4], true);
    if (G[3]){
      g.fillStyle = G[3] === 1 ? "#6dd587" : "#e07a7a";
      g.font = "bold 10px sans-serif";
      g.fillText(G[3] === 1 ? "×2" : "×0",
                 px(G[0]) - 7, py(G[1]) + 5 * S + 12);
    }
  });
  fr.lr.forEach(function(r){
    g.beginPath(); g.arc(px(r[0]), py(r[1]), 3.5 * S - 3, 0, 7);
    g.strokeStyle = ringColor(r[2]); g.lineWidth = 5; g.stroke();
  });
  fr.rb.forEach(function(R, i){
    const c = R[2], s = R[3], hl = 8.5, hw = 7.5;
    const pts = [[hl * c - hw * -s, hl * s - hw * c],
                 [hl * c + hw * -s, hl * s + hw * c],
                 [-hl * c + hw * -s, -hl * s + hw * c],
                 [-hl * c - hw * -s, -hl * s - hw * c]];
    g.beginPath();
    pts.forEach(function(q, k){
      const X = px(R[0] + q[0]), Y = py(R[1] + q[1]);
      k ? g.lineTo(X, Y) : g.moveTo(X, Y);
    });
    g.closePath();
    const red = alliances[i] === "R";
    g.fillStyle = red ? "rgba(224,85,85,.92)" : "rgba(91,141,238,.92)";
    g.fill(); g.strokeStyle = "#15181d"; g.lineWidth = 1.5; g.stroke();
    g.beginPath();
    g.moveTo(px(R[0] + pts[0][0]), py(R[1] + pts[0][1]));
    g.lineTo(px(R[0] + pts[1][0]), py(R[1] + pts[1][1]));
    g.strokeStyle = "#fff"; g.lineWidth = 3; g.stroke();
    for (let k = 0; k < R[5].length; k++){
      g.beginPath();
      g.arc(px(R[0]) + (k ? 6 : -6), py(R[1]) - 8, 4, 0, 7);
      g.fillStyle = ringColor(R[5][k]); g.fill();
      g.strokeStyle = "#222"; g.stroke();
    }
    g.fillStyle = "#fff"; g.font = "bold 12px sans-serif";
    g.fillText(String(i + 1), px(R[0]) - 3, py(R[1]) + 4);
    if (R[6] || R[7]){
      g.fillStyle = R[6] ? "#ffd34d" : "#bbb";
      g.font = "bold 11px sans-serif";
      g.fillText(R[6] ? "T" + R[6] : "C" + R[7] + "…",
                 px(R[0]) + 12, py(R[1]) - 10);
    }
    g.fillStyle = "#d6dbe6"; g.font = "10px sans-serif";
    g.fillText(R[8].slice(0, 20), px(R[0]) - 14, py(R[1]) + 24);
  });
}
'''

# ----------------------------------------------------------- explorer app
APP_TEMPLATE = r'''<!doctype html>
<html><head><meta charset="utf-8"><title>vrcGTO — match explorer</title>
<meta http-equiv="Cache-Control" content="no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache"><meta http-equiv="Expires" content="0">
<style>
 *{box-sizing:border-box}
 body{font-family:system-ui,'Segoe UI',sans-serif;background:#14161a;
      color:#dde;margin:0;height:100vh;overflow:hidden}
 #layout{display:grid;grid-template-columns:250px minmax(610px,1fr) 372px;
         gap:0;height:100vh}
 nav,aside{overflow-y:auto;background:#181b20;padding:10px 12px}
 nav{border-right:1px solid #2a2e35}
 aside{border-left:1px solid #2a2e35}
 main{overflow-y:auto;padding:10px 16px}
 h1{font-size:15px;margin:2px 0 8px;color:#cdd6e4;min-height:18px}
 h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;
    color:#8893a3;margin:14px 0 6px}
 h3{font-size:12px;color:#aab;margin:12px 0 4px;border-bottom:1px solid
    #2a2e35;padding-bottom:3px}
 .item{font-size:12.5px;padding:4px 6px;border-radius:4px;cursor:pointer;
       display:flex;justify-content:space-between;gap:6px;color:#bcc5d2}
 .item:hover{background:#242933}
 .item.sel{background:#2d3542;color:#fff}
 .badge{font-size:11px;border-radius:3px;padding:0 5px;min-width:28px;
        text-align:right}
 .badge.pos{background:rgba(224,85,85,.35)}
 .badge.neg{background:rgba(91,141,238,.35)}
 .badge.zero{background:#2a2e35;color:#889}
 .controls{margin:8px 0;display:flex;gap:8px;align-items:center}
 button,select{background:#2a2e35;color:#dde;border:1px solid #555;
               border-radius:4px;padding:4px 12px;font-size:13px}
 input[type=range]{flex:1}
 canvas.field{background:#43484f;border:1px solid #555;border-radius:4px;
              display:block}
 .chart{background:#1a1d22;border:1px solid #444;border-radius:4px;
        margin-top:10px;display:block}
 .hud{font-size:13px;margin:6px 0;color:#aab;min-height:17px}
 .small{font-size:12px;color:#99a}
 .rsec{margin-bottom:14px}
 .rhead{font-size:12.5px;font-weight:600;padding:4px 6px;border-radius:4px;
        margin-bottom:2px}
 .rhead.red{background:rgba(224,85,85,.18);color:#f0b3b3}
 .rhead.blue{background:rgba(91,141,238,.18);color:#b3c7f0}
 .cur{font-size:11.5px;color:#dfe6f0;font-weight:400;margin-top:2px}
 .seglist{max-height:200px;overflow-y:auto;border:1px solid #242933;
          border-radius:4px}
 .seg{display:flex;gap:8px;font-size:11.5px;padding:2px 6px;cursor:pointer;
      color:#9aa5b5;border-left:3px solid transparent}
 .seg:hover{background:#242933}
 .seg.active{background:#2d3542;color:#fff;border-left-color:#6fd3e0}
 .seg .tm{color:#717d8f;min-width:78px;font-variant-numeric:tabular-nums}
 .help{color:#667;font-size:11.5px;margin-top:10px}
 .loading{color:#889;font-size:13px}
 a{color:#7db4ff}
</style></head><body>
<div id="layout">
 <nav>
  <h2>Examples</h2>
  <div id="menu"></div>
  <h2>Mirror pairs (antisymmetry)</h2>
  <div id="mirrors"></div>
 </nav>
 <main>
  <h1 id="title">pick an example on the left</h1>
  <div class="controls">
   <button id="play">&#9654; play</button>
   <select id="speed">
    <option value="1">1&times;</option><option value="2">2&times;</option>
    <option value="4" selected>4&times;</option>
    <option value="8">8&times;</option><option value="16">16&times;</option>
   </select>
   <input type="range" id="scrub" min="0" value="0">
   <span id="clock" class="hud" style="min-width:86px"></span>
  </div>
  <canvas id="field" class="field" width="576" height="576"></canvas>
  <canvas id="chart" class="chart" width="576" height="92"></canvas>
  <div id="hud" class="hud"></div>
  <div class="help">space = play/pause &middot; &larr;/&rarr; = step
   (shift = &times;10) &middot; click chart to seek &middot; click an action
   on the right to jump to it</div>
 </main>
 <aside>
  <h2>Actions by robot</h2>
  <label class="small"><input type="checkbox" id="follow" checked>
   follow playback</label>
  <div id="sections"></div>
 </aside>
</div>
<script src="data/manifest.js?v=__BUILD__"></script>
<script>
const BUILD = "__BUILD__";
__FIELD_JS__
let rec = null, N = 0, f = 0, playing = false, last = null, acc = 0;
let segs = [], segIdx = [], segEls = [], curEls = [], activeSeg = [];
let selEl = null;

const fieldCv = document.getElementById("field"),
      chartCv = document.getElementById("chart"),
      scrub = document.getElementById("scrub"),
      clock = document.getElementById("clock"),
      playBtn = document.getElementById("play"),
      speedSel = document.getElementById("speed"),
      titleEl = document.getElementById("title"),
      hudEl = document.getElementById("hud"),
      followEl = document.getElementById("follow");

function tfmt(t){ return (t / 10).toFixed(1) + "s"; }

function drawChart(){
  if (!rec) return;
  const g = chartCv.getContext("2d"), W = chartCv.width, H = chartCv.height;
  const pad = 24;
  g.clearRect(0, 0, W, H);
  let mm = 5;
  rec.frames.forEach(function(fr){ mm = Math.max(mm, Math.abs(fr.m)); });
  function X(i){ return pad + i / (N - 1) * (W - 2 * pad); }
  function Y(v){ return H / 2 - v / mm * (H / 2 - 10); }
  g.strokeStyle = "#3a4048";
  g.beginPath(); g.moveTo(pad, H / 2); g.lineTo(W - pad, H / 2); g.stroke();
  g.beginPath();
  for (let i = 0; i < N; i++)
    i ? g.lineTo(X(i), Y(rec.frames[i].m)) : g.moveTo(X(i), Y(rec.frames[i].m));
  g.strokeStyle = "#6fd3e0"; g.lineWidth = 2; g.stroke();
  g.strokeStyle = "#eee";
  g.beginPath(); g.moveTo(X(f), 6); g.lineTo(X(f), H - 6); g.stroke();
  g.fillStyle = "#99a"; g.font = "11px sans-serif";
  g.fillText("margin(t)  ±" + mm.toFixed(0), 6, 12);
}
chartCv.addEventListener("click", function(ev){
  if (!rec) return;
  const r = chartCv.getBoundingClientRect(), pad = 24;
  const x = (ev.clientX - r.left - pad) / (chartCv.width - 2 * pad);
  setFrame(Math.round(x * (N - 1)));
});

function updateActive(){
  for (let ri = 0; ri < 4; ri++){
    const si = segIdx[ri][f];
    if (si !== activeSeg[ri]){
      if (activeSeg[ri] >= 0 && segEls[ri][activeSeg[ri]].classList)
        segEls[ri][activeSeg[ri]].classList.remove("active");
      const el = segEls[ri][si];
      if (el.classList) el.classList.add("active");
      if (followEl.checked && el.scrollIntoView)
        el.scrollIntoView({block: "nearest"});
      activeSeg[ri] = si;
    }
    curEls[ri].textContent = "▸ " + rec.frames[f].rb[ri][8];
  }
}

function sync(){
  if (!rec) return;
  const fr = rec.frames[f];
  scrub.value = f;
  clock.textContent = tfmt(f) + " / " + tfmt(N - 1);
  drawField(fieldCv.getContext("2d"), fr, rec.alliances);
  drawChart();
  updateActive();
  const fm = fr.m >= 0 ? "+" + fr.m : String(fr.m);
  hudEl.textContent = "R " + fr.pr + " : " + fr.pb + " B   margin " + fm +
                      "   (final: " + rec.frames[N - 1].m + ")";
}
function setFrame(n){
  f = Math.max(0, Math.min(N - 1, n));
  sync();
}
function setPlay(v){
  playing = v;
  playBtn.innerHTML = v ? "&#10074;&#10074; pause" : "&#9654; play";
}
playBtn.onclick = function(){
  if (!rec) return;
  if (!playing && f >= N - 1) f = 0;
  setPlay(!playing);
};
scrub.oninput = function(){ if (rec) setFrame(+scrub.value); };
document.addEventListener("keydown", function(e){
  if (e.code === "Space"){ e.preventDefault(); playBtn.onclick(); }
  if (e.key === "ArrowRight") setFrame(f + (e.shiftKey ? 10 : 1));
  if (e.key === "ArrowLeft") setFrame(f - (e.shiftKey ? 10 : 1));
});
function loop(ts){
  if (playing){
    if (last === null) last = ts;
    acc += (ts - last) * 0.001 * 10 * (+speedSel.value);
    const adv = Math.floor(acc);
    if (adv > 0){
      acc -= adv;
      f = Math.min(N - 1, f + adv);
      if (f >= N - 1) setPlay(false);
      sync();
    }
  } else acc = 0;
  last = ts;
  requestAnimationFrame(loop);
}

function buildSections(){
  const root = document.getElementById("sections");
  root.textContent = "";
  segs = []; segIdx = []; segEls = []; curEls = []; activeSeg = [];
  for (let ri = 0; ri < 4; ri++){
    const out = [], idx = new Array(N);
    let cur = null;
    for (let t = 0; t < N; t++){
      const lb = rec.frames[t].rb[ri][8] || "idle";
      if (!cur || cur.label !== lb){
        cur = {start: t, end: t, label: lb};
        out.push(cur);
      } else cur.end = t;
      idx[t] = out.length - 1;
    }
    segs.push(out); segIdx.push(idx); activeSeg.push(-1);

    const sec = document.createElement("div"); sec.className = "rsec";
    const red = rec.alliances[ri] === "R";
    const head = document.createElement("div");
    head.className = "rhead " + (red ? "red" : "blue");
    head.textContent = "R" + (ri + 1) + " — " +
                       (red ? rec.red : rec.blue) +
                       (red ? " (red)" : " (blue)");
    const curEl = document.createElement("div"); curEl.className = "cur";
    head.appendChild(curEl);
    curEls.push(curEl);
    const list = document.createElement("div"); list.className = "seglist";
    const els = [];
    out.forEach(function(sg){
      const d = document.createElement("div"); d.className = "seg";
      const tm = document.createElement("span"); tm.className = "tm";
      tm.textContent = tfmt(sg.start) + "–" + tfmt(sg.end);
      const lb = document.createElement("span");
      lb.textContent = sg.label;
      d.appendChild(tm); d.appendChild(lb);
      d.onclick = function(){ setFrame(sg.start); };
      list.appendChild(d);
      els.push(d);
    });
    segEls.push(els);
    sec.appendChild(head); sec.appendChild(list);
    root.appendChild(sec);
  }
}

function init(data){
  rec = data;
  N = rec.frames.length;
  scrub.max = N - 1;
  f = 0;
  setPlay(false);
  titleEl.textContent = rec.config + " — " + rec.red + " (red) vs " +
                        rec.blue + " (blue), seed " + rec.seed;
  buildSections();
  sync();
}

window.__MATCHES = window.__MATCHES || {};
function loadMatch(entry){
  if (window.__MATCHES[entry.key]){
    init(window.__MATCHES[entry.key]);
    return;
  }
  titleEl.textContent = "loading " + entry.file + " …";
  const sc = document.createElement("script");
  sc.src = "data/" + entry.file + "?v=" + BUILD;
  sc.onload = function(){ init(window.__MATCHES[entry.key]); };
  sc.onerror = function(){
    titleEl.textContent = "failed to load data/" + entry.file;
  };
  (document.head || document.body).appendChild(sc);
}

function buildMenu(){
  const root = document.getElementById("menu");
  let lastCfg = null;
  MANIFEST.entries.forEach(function(e){
    if (e.cfg !== lastCfg){
      const h = document.createElement("h3");
      h.textContent = e.cfg;
      root.appendChild(h);
      lastCfg = e.cfg;
    }
    const d = document.createElement("div"); d.className = "item";
    const lb = document.createElement("span");
    lb.textContent = e.red + " vs " + e.blue;
    const b = document.createElement("span");
    b.className = "badge " + (e.margin > 0 ? "pos" :
                              (e.margin < 0 ? "neg" : "zero"));
    b.textContent = (e.margin > 0 ? "+" : "") + e.margin;
    d.appendChild(lb); d.appendChild(b);
    d.onclick = function(){
      if (selEl && selEl.classList) selEl.classList.remove("sel");
      if (d.classList) d.classList.add("sel");
      selEl = d;
      loadMatch(e);
    };
    e.el = d;
    root.appendChild(d);
  });
  const mroot = document.getElementById("mirrors");
  MANIFEST.mirrors.forEach(function(m){
    const a = document.createElement("a");
    a.href = m.file; a.target = "_blank";
    a.textContent = m.label;
    const d = document.createElement("div"); d.className = "item";
    d.appendChild(a);
    mroot.appendChild(d);
  });
}

buildMenu();
if (MANIFEST.entries.length){
  const first = MANIFEST.entries[0];
  if (first.el && first.el.classList) first.el.classList.add("sel");
  selEl = first.el;
  loadMatch(first);
}
requestAnimationFrame(loop);
</script></body></html>
'''

# ------------------------------------------------- standalone/mirror page
TEMPLATE = r'''<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 body{font-family:system-ui,'Segoe UI',sans-serif;background:#14161a;
      color:#dde;margin:16px}
 h1{font-size:17px;margin:4px 0 10px}
 .controls{margin:10px 0;display:flex;gap:10px;align-items:center;
           max-width:1170px}
 button,select{background:#2a2e35;color:#dde;border:1px solid #555;
               border-radius:4px;padding:4px 12px;font-size:14px}
 input[type=range]{flex:1}
 .panes{display:flex;gap:14px;flex-wrap:wrap}
 .hud{font-size:13px;margin:4px 0;color:#aab;min-height:17px}
 canvas.field{background:#43484f;border:1px solid #555;border-radius:4px}
 .chart{background:#1a1d22;border:1px solid #444;border-radius:4px;
        margin-top:12px;display:block}
 .check{font-size:13px;margin-top:6px}
 .ok{color:#7c7}.bad{color:#e88}
 .help{color:#778;font-size:12px;margin-top:8px}
</style></head><body>
<h1>__TITLE__</h1>
<div class="controls">
 <button id="play">&#9654; play</button>
 <select id="speed">
  <option value="1">1&times;</option><option value="2">2&times;</option>
  <option value="4" selected>4&times;</option>
  <option value="8">8&times;</option><option value="16">16&times;</option>
 </select>
 <input type="range" id="scrub" min="0" value="0">
 <span id="clock" class="hud" style="min-width:90px"></span>
</div>
<div class="panes" id="panes"></div>
<canvas id="chart" class="chart" width="1166" height="130"></canvas>
<div id="mcheck" class="check"></div>
<div class="help">space = play/pause &middot; arrows = step (shift =
 &times;10) &middot; margin chart: click to seek</div>
<script>
const DATA = __PAYLOAD__;
__FIELD_JS__
const panes = DATA.panes, N = panes[0].frames.length;
let f = 0, playing = false, last = null, acc = 0;

const paneRoot = document.getElementById("panes");
panes.forEach(function(p){
  const d = document.createElement("div");
  const h = document.createElement("div"); h.className = "hud";
  const cv = document.createElement("canvas");
  cv.width = FW; cv.height = FW; cv.className = "field";
  d.appendChild(h); d.appendChild(cv); paneRoot.appendChild(d);
  p.cv = cv; p.hud = h;
  p.M = p.frames.map(function(fr){ return fr.m; });
});

function drawPane(p, fr){
  drawField(p.cv.getContext("2d"), fr, p.alliances);
  const fm = fr.m >= 0 ? "+" + fr.m : String(fr.m);
  p.hud.textContent = p.label + "   |   R " + fr.pr + " : " + fr.pb +
                      " B   margin " + fm;
}

const chart = document.getElementById("chart");
function drawChart(){
  const g = chart.getContext("2d"), W = chart.width, H = chart.height;
  const pad = 28;
  g.clearRect(0, 0, W, H);
  let mm = 5;
  panes.forEach(function(p){ p.M.forEach(function(v){
    mm = Math.max(mm, Math.abs(v)); }); });
  function X(i){ return pad + i / (N - 1) * (W - 2 * pad); }
  function Y(v){ return H / 2 - v / mm * (H / 2 - 12); }
  g.strokeStyle = "#3a4048";
  g.beginPath(); g.moveTo(pad, H / 2); g.lineTo(W - pad, H / 2); g.stroke();
  const styles = [["#6fd3e0", []], ["#f0a050", [6, 5]]];
  panes.forEach(function(p, pi){
    g.beginPath();
    for (let i = 0; i < N; i++){
      const v = pi === 1 ? -p.M[i] : p.M[i];
      i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v));
    }
    g.strokeStyle = styles[pi][0]; g.setLineDash(styles[pi][1]);
    g.lineWidth = 2; g.stroke(); g.setLineDash([]);
  });
  g.strokeStyle = "#eee";
  g.beginPath(); g.moveTo(X(f), 8); g.lineTo(X(f), H - 8); g.stroke();
  g.fillStyle = "#99a"; g.font = "11px sans-serif";
  g.fillText("margin(t)  ±" + mm.toFixed(0), 6, 14);
  if (panes.length > 1)
    g.fillText("cyan: margin(C)   orange dashed: −margin(mirror C)",
               W - 330, 14);
}
chart.addEventListener("click", function(ev){
  const r = chart.getBoundingClientRect(), pad = 28;
  const x = (ev.clientX - r.left - pad) / (chart.width - 2 * pad);
  f = Math.max(0, Math.min(N - 1, Math.round(x * (N - 1))));
  sync();
});

const scrub = document.getElementById("scrub"),
      clock = document.getElementById("clock"),
      playBtn = document.getElementById("play"),
      speedSel = document.getElementById("speed");
scrub.max = N - 1;
function sync(){
  scrub.value = f;
  clock.textContent = (f / 10).toFixed(1) + "s / " +
                      ((N - 1) / 10).toFixed(0) + "s";
  panes.forEach(function(p){ drawPane(p, p.frames[f]); });
  drawChart();
}
function setPlay(v){
  playing = v;
  playBtn.innerHTML = v ? "&#10074;&#10074; pause" : "&#9654; play";
}
playBtn.onclick = function(){
  if (!playing && f >= N - 1) f = 0;
  setPlay(!playing);
};
scrub.oninput = function(){ f = +scrub.value; sync(); };
document.addEventListener("keydown", function(e){
  if (e.code === "Space"){ e.preventDefault(); playBtn.onclick(); }
  if (e.key === "ArrowRight"){
    f = Math.min(N - 1, f + (e.shiftKey ? 10 : 1)); sync(); }
  if (e.key === "ArrowLeft"){
    f = Math.max(0, f - (e.shiftKey ? 10 : 1)); sync(); }
});
function loop(ts){
  if (playing){
    if (last === null) last = ts;
    acc += (ts - last) * 0.001 * 10 * (+speedSel.value);
    const adv = Math.floor(acc);
    if (adv > 0){
      acc -= adv;
      f = Math.min(N - 1, f + adv);
      if (f >= N - 1) setPlay(false);
      sync();
    }
  } else acc = 0;
  last = ts;
  requestAnimationFrame(loop);
}
if (panes.length > 1){
  let dev = 0;
  for (let i = 0; i < N; i++)
    dev = Math.max(dev, Math.abs(panes[0].M[i] + panes[1].M[i]));
  const el = document.getElementById("mcheck");
  el.className = "check " + (dev === 0 ? "ok" : "bad");
  el.textContent = (dev === 0 ? "✓ " : "✗ ") +
      "antisymmetry: max over all ticks of |margin(C) + margin(mirror C)| = "
      + dev + (dev === 0 ? "  (exact, every tick)" : "  -- VIOLATED");
}
sync();
requestAnimationFrame(loop);
</script></body></html>
'''


def render(panes, title):
    payload = json.dumps({'panes': panes}, separators=(',', ':'))
    return (TEMPLATE.replace('__FIELD_JS__', FIELD_JS)
                    .replace('__TITLE__', title)
                    .replace('__PAYLOAD__', payload))


def write_replay(outdir, cfg, red, blue, seed=0, mirror=False):
    panes = [record_match(cfg, red, blue, seed)]
    title = f'{cfg} — {red} (red) vs {blue} (blue), seed {seed}'
    name = f'{cfg}__{red}_vs_{blue}'
    if mirror:
        panes.append(record_match(cfg, red, blue, seed, mirror=True))
        title += ' — mirror pair (the antisymmetry unit test, live)'
        name += '__mirror'
    path = os.path.join(outdir, name + '.html')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(render(panes, title))
    return path


# The menu is intentionally focused: the agents worth comparing (the holistic
# gto, the exploiter, and the balanced baseline) on ASYMMETRIC starts only --
# symmetric starts just end near 0 and aren't interesting to watch.
VIZ_STRATEGIES = ['gto', 'hybrid', 'double-corner-camp', 'balanced', 'copycat']
VIZ_CONFIGS = ['asym_rings', 'asym_goals', 'test_position']
MIRROR_EXAMPLES = [('test_position', 'gto', 'copycat'),
                   ('asym_goals', 'double-corner-camp', 'balanced'),
                   ('asym_goals', 'gto', 'hybrid')]


def build_app(outdir):
    """The match explorer: viz/app.html + viz/data/*.js (one per matchup,
    loaded lazily by script tag -- works from file://)."""
    datadir = os.path.join(outdir, 'data')
    os.makedirs(datadir, exist_ok=True)
    entries = []
    for cfg in VIZ_CONFIGS:
        for red in VIZ_STRATEGIES:
            for blue in VIZ_STRATEGIES:
                rec = record_match(cfg, red, blue, 0)
                key = f'{cfg}__{red}_vs_{blue}'
                fname = key + '.js'
                with open(os.path.join(datadir, fname), 'w',
                          encoding='utf-8') as fh:
                    fh.write('window.__MATCHES = window.__MATCHES || {};\n')
                    fh.write(f'window.__MATCHES[{json.dumps(key)}] = ')
                    json.dump(rec, fh, separators=(',', ':'))
                    fh.write(';\n')
                entries.append({'cfg': cfg, 'red': red, 'blue': blue,
                                'key': key, 'file': fname,
                                'margin': rec['frames'][-1]['m']})
        print(f'  recorded {cfg} ({len(VIZ_STRATEGIES) ** 2} matchups)')
    mirrors = []
    for cfg, red, blue in MIRROR_EXAMPLES:
        p = write_replay(outdir, cfg, red, blue, mirror=True)
        mirrors.append({'label': f'{cfg}: {red} vs {blue}',
                        'file': os.path.basename(p)})
        print('  wrote', p)
    with open(os.path.join(datadir, 'manifest.js'), 'w',
              encoding='utf-8') as fh:
        fh.write('window.MANIFEST = ')
        json.dump({'entries': entries, 'mirrors': mirrors}, fh,
                  separators=(',', ':'))
        fh.write(';\n')
    path = os.path.join(outdir, 'app.html')
    build = str(int(time.time()))         # cache-buster: forces browsers to
    #                                       reload data/*.js after a regenerate
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(APP_TEMPLATE.replace('__FIELD_JS__', FIELD_JS)
                             .replace('__BUILD__', build))
    print('  wrote', path, '(build', build + ')')
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', nargs='?', choices=list(CONFIGS))
    ap.add_argument('red', nargs='?', choices=list(STRATEGIES))
    ap.add_argument('blue', nargs='?', choices=list(STRATEGIES))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mirror', action='store_true',
                    help='add the mirrored run as a synced second pane')
    ap.add_argument('--outdir', default='viz')
    args = ap.parse_args()
    if args.config is None:
        build_app(args.outdir)
    elif args.red is None or args.blue is None:
        ap.error('need CONFIG RED BLUE (or no arguments for the app)')
    else:
        os.makedirs(args.outdir, exist_ok=True)
        print('  wrote', write_replay(args.outdir, args.config, args.red,
                                      args.blue, args.seed, args.mirror))


if __name__ == '__main__':
    main()
