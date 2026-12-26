#!/usr/bin/env python
"""
plot_episodes.py — 記録したエピソード (output/episodes/*) を、ブラウザで見る HTML にまとめる。

    python scripts/plot_episodes.py            # output/episodes_view.html を作る
    open output/episodes_view.html

- 人 (リーダーアームのデモ、meta の operator=human) とロボット (スクリプト運転) を、ラベルで分けて表示
- 各関節の時系列 (位置 / 電流 / 負荷)。腕の図で、どの関節かが分かる。図の関節を押すと、その関節だけを大きく表示
- エピソードを 1 つずつ選ぶ (一覧の ● で 表示/非表示、名前で、そのエピソードだけ)。または、グループごとの平均と標準偏差
- 時間軸は、秒 (そろえずに) か、正規化 (開始 0 〜 終了 1。長さの違うデモを重ねる)
外部のライブラリは使わない (1 つの HTML で完結)。
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tissue_pickup import config
from tissue_pickup.robot import kinematics as kin

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DT = 0.1   # 表示用の間隔 [s] (記録は 30Hz)


def load_episode(d: Path) -> dict | None:
    try:
        meta = json.loads((d / "meta.json").read_text())
        rows = [json.loads(l) for l in (d / "state.jsonl").read_text().splitlines() if l]
    except (OSError, ValueError):
        return None
    if len(rows) < 10:
        return None
    t0 = meta["start"]
    dur = meta["end"] - t0
    t = np.array([r["t"] - t0 for r in rows])
    grid = np.arange(0.0, dur, DT)

    def series(kind: str, j: str) -> list:
        v = np.array([(r.get(kind) or {}).get(j, 0.0) or 0.0 for r in rows], float)
        return [round(float(x), 2) for x in np.interp(grid, t, v)]

    try:
        acts = [json.loads(l) for l in (d / "actions.jsonl").read_text().splitlines() if l]
        ta = np.array([r["t"] - t0 for r in acts])
        A = np.array([r["q"] + [r["grip"]] for r in acts])
        cmd = np.stack([np.interp(grid, ta, A[:, i]) for i in range(6)], axis=1)
    except (OSError, ValueError, KeyError):
        cmd = None
    P = np.stack([np.interp(grid, t, np.array([r["pos"][j] for r in rows], float)) for j in JOINTS], axis=1)
    cur = np.stack([np.interp(grid, t, np.array([(r.get("current") or {}).get(j, 0) or 0 for r in rows], float)) for j in JOINTS], axis=1)
    out = {"id": d.name, "operator": meta.get("operator", "robot"), "success": bool(meta.get("success")),
           "reason": meta.get("reason"), "dur": round(dur, 2), "n": len(grid),
           "pos": {j: series("pos", j) for j in JOINTS},
           "current": {j: series("current", j) for j in JOINTS},
           "load": {j: series("load", j) for j in JOINTS}}
    r1 = lambda a: [round(float(x), 2) for x in a]
    out["err"] = {j: r1(cmd[:, i] - P[:, i]) if cmd is not None else [0.0] * len(grid) for i, j in enumerate(JOINTS)}
    tip = lambda Q: np.array([[kin.pose_of(dict(zip(kin.ARM_JOINTS, q[:5])))[k] for k in "xyz"] for q in Q]) * 1000.0   # [mm]
    tm = tip(P)
    tc = tip(cmd) if cmd is not None else tm
    sp = np.hypot(*np.gradient(tm[:, :2], DT, axis=0).T) if len(grid) > 2 else np.zeros(len(grid))
    sp3 = np.linalg.norm(np.gradient(tm, DT, axis=0), axis=1)
    out["derived"] = {"tipz": r1(tm[:, 2]), "zerr": r1(tc[:, 2] - tm[:, 2]), "speed": r1(sp3),
                      "curSum": r1(np.abs(cur[:, :5]).sum(axis=1)), "gripCur": r1(cur[:, 5])}
    g = P[:, 5]
    lo, hi = np.percentile(g, 3), np.percentile(g, 95)
    below = np.nonzero(g < lo + 0.35 * (hi - lo))[0]
    out["tg"] = round(float(grid[below[0]]), 2) if below.size else None     # 把持の瞬間 (グリッパーが閉じ始めて、しきい値を下回った時刻)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.output_dir() / "episodes"))
    ap.add_argument("--out", default=str(config.output_dir() / "episodes_view.html"))
    ap.add_argument("--min-dur", type=float, default=5.0, help="これより短いエピソードは除く [s]")
    args = ap.parse_args()
    eps = []
    for d in sorted(Path(args.root).iterdir()):
        if d.is_dir() and not d.name.startswith("test_"):
            e = load_episode(d)
            if e and e["dur"] >= args.min_dur:
                eps.append(e)
    html = TEMPLATE.replace("__DATA__", json.dumps({"dt": DT, "joints": JOINTS, "episodes": eps}, ensure_ascii=False, separators=(",", ":")))
    Path(args.out).write_text(html)
    h = sum(e["operator"] == "human" for e in eps)
    print(f"{len(eps)} エピソード (人 {h} / ロボット {len(eps) - h}) → {args.out}")


TEMPLATE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>エピソードの可視化</title>
<style>
:root{--bg:#fff;--fg:#1d1d1f;--mut:#6b6b70;--line:#d8d8dc;--human:#1f6feb;--robot:#e8590c;--panel:#f6f6f8}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececee;--mut:#9a9aa0;--line:#38383d;--human:#58a6ff;--robot:#ff922b;--panel:#202024}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,"Hiragino Sans",sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 20px;border-bottom:1px solid var(--line);display:flex;gap:20px;flex-wrap:wrap;align-items:center}
h1{font-size:16px;margin:0 8px 0 0}.ctl{display:flex;gap:6px;align-items:center}.ctl b{color:var(--mut);font-weight:500;font-size:12px}
.seg button{border:1px solid var(--line);background:var(--bg);color:var(--fg);padding:4px 10px;cursor:pointer;font-size:13px}
.seg button:first-child{border-radius:6px 0 0 6px}.seg button:last-child{border-radius:0 6px 6px 0}.seg button+button{margin-left:-1px}
.seg button.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}
main{display:grid;grid-template-columns:260px 1fr;gap:0;min-height:calc(100vh - 56px)}
aside{border-right:1px solid var(--line);padding:14px;background:var(--panel);overflow:auto;max-height:calc(100vh - 56px)}
aside h2{font-size:12px;color:var(--mut);margin:14px 0 6px;font-weight:600}aside h2:first-child{margin-top:0}
.grp{display:flex;align-items:center;gap:8px;margin:10px 0 4px;font-weight:600}.grp .dot{width:10px;height:10px;border-radius:50%}
.ep{display:flex;gap:6px;align-items:center;padding:2px 4px;border-radius:4px;font-size:12px;cursor:pointer}.ep:hover{background:var(--line)}
.ep .sw{width:12px;height:12px;border-radius:3px;border:2px solid;flex:none}.ep .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ep .mt{color:var(--mut);font-variant-numeric:tabular-nums}.ep.off{opacity:.38}.ep.solo{background:var(--line);font-weight:600}
.small{font-size:12px;color:var(--mut)}.link{color:var(--mut);cursor:pointer;text-decoration:underline;margin-right:10px}
#arm{width:100%;height:auto;display:block;background:var(--bg);border:1px solid var(--line);border-radius:8px}
#arm .j{cursor:pointer}#arm .j circle{fill:var(--bg);stroke:var(--mut);stroke-width:2}#arm .j text{font-size:11px;fill:var(--fg)}
#arm .j.on circle{fill:var(--fg);stroke:var(--fg)}#arm .j.on text{font-weight:700}#arm .link-l{stroke:var(--mut);stroke-width:5;stroke-linecap:round}
#charts{padding:14px;display:grid;gap:12px;align-content:start}
.chart{border:1px solid var(--line);border-radius:8px;padding:8px 10px;background:var(--bg)}
.chart h3{margin:0 0 4px;font-size:13px;display:flex;justify-content:space-between}.chart h3 span{color:var(--mut);font-weight:400;font-size:12px}
canvas{width:100%;display:block}
#tip{position:fixed;pointer-events:none;background:var(--fg);color:var(--bg);padding:5px 8px;border-radius:6px;font-size:12px;display:none;white-space:pre;z-index:9;font-variant-numeric:tabular-nums}
.leg{display:flex;gap:14px;font-size:12px;color:var(--mut);align-items:center;flex-wrap:wrap;margin-top:6px}.leg i{display:inline-block;width:18px;height:0;border-top:3px solid;vertical-align:middle;margin-right:4px}
</style></head><body>
<header><h1>エピソードの可視化</h1>
<div class="ctl"><b>対象</b><span class="seg" id="grp"></span></div>
<div class="ctl"><b>信号</b><span class="seg" id="sig"></span></div>
<div class="ctl"><b>時間軸</b><span class="seg" id="tm"></span></div>
<div class="ctl"><b>表示</b><span class="seg" id="mode"></span></div>
<div class="ctl"><b>成否</b><span class="seg" id="succ"></span></div>
<div class="small" id="summary"></div></header>
<main><aside>
<h2>どの関節か (押すと、その関節だけ大きく)</h2><svg id="arm" viewBox="0 0 240 190"></svg>
<div class="small" style="margin-top:6px"><span class="link" id="allj">全関節に戻す</span></div>
<h2>エピソード</h2><div class="small"><span class="link" id="all">すべて表示</span><span class="link" id="none">すべて消す</span></div>
<div id="list"></div></aside>
<section id="charts"></section></main><div id="tip"></div>
<script>
const D=__DATA__;const J=D.joints;
const JN={shoulder_pan:"① 肩の回転 (pan)",shoulder_lift:"② 肩の持ち上げ (lift)",elbow_flex:"③ 肘 (elbow)",wrist_flex:"④ 手首の曲げ (wrist flex)",wrist_roll:"⑤ 手首の回転 (wrist roll)",gripper:"⑥ グリッパー (ピンセット)"};
const UNIT={pos:"度 (グリッパーは 0〜100)",current:"サーボの電流 (生の値)",load:"サーボの負荷 (生の値)",err:"指令 − 実測 [度] (動かそうとした分と、実際に動いた分の差)"};
const st={grp:"joint",sig:"pos",tm:"abs",mode:"both",succ:"all",joint:null,hidden:new Set(),solo:null};
const DK=["tipz","zerr","speed","curSum","gripCur"];
const DN={tipz:"手先の高さ z (実測)",zerr:"高さの追従誤差 (指令 − 実測)  ← 正 = 指令のほうが低い = 床・豆に押し付けている目安",speed:"手先の速さ",curSum:"腕 5 関節の電流の合計 (絶対値)",gripCur:"グリッパーの電流  ← 豆を挟むと上がる"};
const DU={tipz:"mm (土台基準)",zerr:"mm",speed:"mm/s",curSum:"生の値の和",gripCur:"生の値"};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function seg(id,opts,key){const el=document.getElementById(id);el.innerHTML="";opts.forEach(([v,l])=>{const b=document.createElement("button");b.textContent=l;b.className=st[key]===v?"on":"";b.onclick=()=>{st[key]=v;seg(id,opts,key);draw()};el.appendChild(b)})}
function ctrls(){seg("grp",[["joint","関節"],["derived","手先・接触"]],"grp");seg("sig",[["pos","位置"],["err","追従誤差"],["current","電流"],["load","負荷"]],"sig");seg("tm",[["abs","秒"],["norm","正規化 (0〜1)"],["grasp","把持の瞬間で揃える"]],"tm");
seg("mode",[["ind","個別"],["mean","平均±標準偏差"],["both","両方"]],"mode");seg("succ",[["all","すべて"],["ok","成功のみ"]],"succ")}
// ---- 色: グループごとに、色相を固定して、明るさを変える
const G={human:{name:"人 (リーダーアーム)",c:"--human"},robot:{name:"ロボット (スクリプト)",c:"--robot"}};
D.episodes.forEach((e,i)=>{e.idx=i});
function colorOf(e){const g=D.episodes.filter(x=>x.operator===e.operator);const k=g.indexOf(e);const n=g.length;const base=css(G[e.operator].c);return mix(base,k/Math.max(n-1,1))}
function mix(hex,t){const h=hex.replace("#","");const r=parseInt(h.slice(0,2),16),g=parseInt(h.slice(2,4),16),b=parseInt(h.slice(4,6),16);const f=0.72+0.5*t; // 0.72〜1.22 の明るさ
const cl=v=>Math.max(0,Math.min(255,Math.round(v*f)));return `rgb(${cl(r)},${cl(g)},${cl(b)})`}
function visible(e){if(st.solo!==null)return e.id===st.solo;if(st.hidden.has(e.id))return false;if(st.succ==="ok"&&!e.success)return false;return true}
function buildList(){const L=document.getElementById("list");L.innerHTML="";
for(const op of ["human","robot"]){const g=D.episodes.filter(e=>e.operator===op);const h=document.createElement("div");h.className="grp";
h.innerHTML=`<span class="dot" style="background:var(${G[op].c})"></span>${G[op].name} <span class="small">${g.length} 件 / 成功 ${g.filter(e=>e.success).length}</span>`;L.appendChild(h);
g.forEach(e=>{const r=document.createElement("div");r.className="ep";r.dataset.id=e.id;const c=colorOf(e);
r.innerHTML=`<span class="sw" style="border-color:${c};background:${e.success?c:"transparent"}"></span><span class="nm" title="${e.id}">${e.id.replace(/^(tele|bean)_/,"").replace("_"," ")}</span><span class="mt">${e.dur.toFixed(0)}s${e.success?"":" ✕"}</span>`;
r.onclick=ev=>{if(ev.shiftKey||ev.altKey){st.solo=st.solo===e.id?null:e.id}else{st.solo=null;st.hidden.has(e.id)?st.hidden.delete(e.id):st.hidden.add(e.id)}refreshList();draw()};L.appendChild(r)})}
refreshList()}
function refreshList(){document.querySelectorAll(".ep").forEach(r=>{const e=D.episodes.find(x=>x.id===r.dataset.id);r.classList.toggle("off",!visible(e));r.classList.toggle("solo",st.solo===e.id)})}
document.getElementById("all").onclick=()=>{st.hidden.clear();st.solo=null;refreshList();draw()};
document.getElementById("none").onclick=()=>{D.episodes.forEach(e=>st.hidden.add(e.id));st.solo=null;refreshList();draw()};
document.getElementById("allj").onclick=()=>{st.joint=null;drawArm();draw()};
// ---- 腕の図 (横から見た概略。関節の位置は、おおまかな目安)
const AP={shoulder_pan:[40,160],shoulder_lift:[56,128],elbow_flex:[118,70],wrist_flex:[182,70],wrist_roll:[206,86],gripper:[222,112]};
function drawArm(){const s=document.getElementById("arm");let h=`<line class="link-l" x1="30" y1="170" x2="82" y2="170"/><line class="link-l" x1="56" y1="170" x2="56" y2="128"/><line class="link-l" x1="56" y1="128" x2="118" y2="70"/><line class="link-l" x1="118" y1="70" x2="182" y2="70"/><line class="link-l" x1="182" y1="70" x2="206" y2="86"/><line class="link-l" x1="206" y1="86" x2="222" y2="112"/>`;
J.forEach((j,i)=>{const [x,y]=AP[j];const on=st.joint===null||st.joint===j;h+=`<g class="j ${st.joint===j?"on":""}" data-j="${j}"><circle cx="${x}" cy="${y}" r="11" style="${on?"":"opacity:.45"}"/><text x="${x}" y="${y+4}" text-anchor="middle" style="${st.joint===j?"fill:var(--bg)":""}">${i+1}</text></g>`});
h+=`<text x="10" y="16" font-size="11" fill="var(--mut)">${st.joint?JN[st.joint]:"全関節 (番号 = 下の各グラフの番号)"}</text>`;s.innerHTML=h;
s.querySelectorAll(".j").forEach(g=>g.onclick=()=>{st.joint=st.joint===g.dataset.j?null:g.dataset.j;drawArm();draw()})}
// ---- グラフ
function seriesOf(e,j){return DK.includes(j)?e.derived[j]:e[st.sig][j]}
const TG=e=>e.tg==null?0:e.tg;     // 把持の瞬間 [s]
function valueAt(e,k,tau){const a=seriesOf(e,k);const i=Math.round((tau+TG(e))/D.dt);return i>=0&&i<a.length?a[i]:null}
function resample(e,j,T,n){ // 正規化: 0〜1 を n 点へ
const a=seriesOf(e,j),m=a.length;const out=new Array(n);for(let i=0;i<n;i++){const x=i/(n-1)*(m-1);const k=Math.floor(x),f=x-k;out[i]=k+1<m?a[k]*(1-f)+a[k+1]*f:a[m-1]}return out}
function stats(es,j){ // [{t, mean, sd, n}] を、絶対時間か正規化で
if(!es.length)return[];if(st.tm==="norm"){const n=101;const R=es.map(e=>resample(e,j,0,n));return Array.from({length:n},(_,i)=>{const v=R.map(r=>r[i]);return agg(i/(n-1),v)})}
if(st.tm==="grasp"){const need=Math.max(2,Math.ceil(0.4*es.length));const lo=Math.min(...es.map(e=>-TG(e))),hi=Math.max(...es.map(e=>e.dur-TG(e)));const out=[];for(let tau=lo;tau<=hi;tau+=D.dt){const v=es.map(e=>valueAt(e,j,tau)).filter(x=>x!==null);if(v.length>=need)out.push(agg(tau,v))}return out}
const dt=D.dt;const m=Math.max(...es.map(e=>e.n));const need=Math.max(2,Math.ceil(0.4*es.length));   // 終盤で本数が減ると、平均が暴れる。全体の 4 割以上が残る所だけ
const out=[];for(let i=0;i<m;i++){const v=es.filter(e=>i<e.n).map(e=>seriesOf(e,j)[i]);if(v.length>=need)out.push(agg(i*dt,v))}return out}
function agg(t,v){const m=v.reduce((a,b)=>a+b,0)/v.length;const sd=Math.sqrt(v.reduce((a,b)=>a+(b-m)**2,0)/v.length);return{t,mean:m,sd,n:v.length}}
function xyOf(e,j){const a=seriesOf(e,j);if(st.tm==="norm")return a.map((v,i)=>[i/(a.length-1),v]);if(st.tm==="grasp")return a.map((v,i)=>[i*D.dt-TG(e),v]);return a.map((v,i)=>[i*D.dt,v])}
function draw(){const root=document.getElementById("charts");const der=st.grp==="derived";const js=der?DK:(st.joint?[st.joint]:J);const big=!der&&st.joint;root.style.gridTemplateColumns=big?"1fr":"repeat(auto-fit,minmax(420px,1fr))";
document.getElementById("sig").style.opacity=der?.35:1;document.getElementById("sig").style.pointerEvents=der?"none":"auto";
const vis=D.episodes.filter(visible);const hum=vis.filter(e=>e.operator==="human"),rob=vis.filter(e=>e.operator==="robot");
document.getElementById("summary").textContent=`表示中: 人 ${hum.length} / ロボット ${rob.length}`;
root.innerHTML="";const cvs=[];js.forEach(j=>{const c=document.createElement("div");c.className="chart";
c.innerHTML=`<h3>${der?DN[j]:JN[j]}<span>${der?DU[j]:UNIT[st.sig]}</span></h3><canvas></canvas>`;root.appendChild(c);const cv=c.querySelector("canvas");cv.style.height=(big?420:230)+"px";cvs.push([cv,j])});
cvs.forEach(([cv,j])=>plot(cv,j,vis,hum,rob));   // 全部を並べてから、幅を測って描く
const lg=document.createElement("div");lg.className="leg";lg.innerHTML=`<span><i style="border-color:var(--human)"></i>人</span><span><i style="border-color:var(--robot)"></i>ロボット</span><span>実線=成功 / 破線=失敗</span><span>帯 = 平均 ± 標準偏差 (秒表示では、全体の 4 割以上が残る区間だけ)</span><span>Shift+クリック = そのエピソードだけ</span><span>把持の瞬間 = グリッパーが閉じ始めて、開閉の幅の 35% を下回った時刻</span>`;root.appendChild(lg)}
function plot(cv,j,vis,hum,rob){const dpr=window.devicePixelRatio||1;const W=cv.clientWidth,H=cv.clientHeight;cv.width=W*dpr;cv.height=H*dpr;const g=cv.getContext("2d");g.scale(dpr,dpr);
const L=46,R=10,T=8,B=24;const mode=st.mode;const showInd=mode!=="mean",showMean=mode!=="ind";
const S={human:stats(hum,j),robot:stats(rob,j)};
let x0=0,x1=st.tm==="norm"?1:Math.max(1,...vis.map(e=>e.dur)),y0=Infinity,y1=-Infinity;
if(st.tm==="grasp"&&vis.length){x0=Math.min(...vis.map(e=>-TG(e)));x1=Math.max(...vis.map(e=>e.dur-TG(e)))}
if(showInd)vis.forEach(e=>seriesOf(e,j).forEach(v=>{y0=Math.min(y0,v);y1=Math.max(y1,v)}));
if(showMean)["human","robot"].forEach(k=>S[k].forEach(p=>{y0=Math.min(y0,p.mean-p.sd);y1=Math.max(y1,p.mean+p.sd)}));
if(!isFinite(y0)){g.fillStyle=css("--mut");g.fillText("表示するエピソードがありません",L,H/2);return}
const pad=(y1-y0||1)*.06;y0-=pad;y1+=pad;const X=x=>L+(x-x0)/(x1-x0)*(W-L-R),Y=y=>H-B-(y-y0)/(y1-y0)*(H-B-T);
cv._m={X,Y,L,R,T,B,W,H,x0,x1,y0,y1,j};
g.strokeStyle=css("--line");g.fillStyle=css("--mut");g.font="11px sans-serif";g.lineWidth=1;g.textAlign="right";
for(let i=0;i<=4;i++){const y=y0+(y1-y0)*i/4;g.beginPath();g.moveTo(L,Y(y));g.lineTo(W-R,Y(y));g.stroke();g.fillText(Math.abs(y)>=100?y.toFixed(0):y.toFixed(1),L-5,Y(y)+4)}
g.textAlign="center";const nx=st.tm==="norm"?5:Math.min(8,Math.ceil((x1-x0)/5));for(let i=0;i<=nx;i++){const x=x0+(x1-x0)*i/nx;g.fillText(st.tm==="norm"?x.toFixed(1):x.toFixed(0)+"s",X(x),H-8)}
if(st.tm==="grasp"&&x0<0&&x1>0){g.strokeStyle=css("--fg");g.globalAlpha=.5;g.setLineDash([4,4]);g.beginPath();g.moveTo(X(0),T);g.lineTo(X(0),H-B);g.stroke();g.setLineDash([]);g.globalAlpha=1;g.fillStyle=css("--fg");g.fillText("把持",X(0),T+10)}
if(showInd)vis.forEach(e=>{const c=colorOf(e);g.strokeStyle=c;g.globalAlpha=mode==="both"?.38:.9;g.lineWidth=1.2;g.setLineDash(e.success?[]:[5,4]);g.beginPath();xyOf(e,j).forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke()});
g.setLineDash([]);g.globalAlpha=1;
if(showMean)["human","robot"].forEach(k=>{const s=S[k];if(s.length<2)return;const c=css(G[k].c);
g.fillStyle=c;g.globalAlpha=.18;g.beginPath();s.forEach((p,i)=>i?g.lineTo(X(p.t),Y(p.mean+p.sd)):g.moveTo(X(p.t),Y(p.mean+p.sd)));for(let i=s.length-1;i>=0;i--)g.lineTo(X(s[i].t),Y(s[i].mean-s[i].sd));g.closePath();g.fill();
g.globalAlpha=1;g.strokeStyle=c;g.lineWidth=2.6;g.beginPath();s.forEach((p,i)=>i?g.lineTo(X(p.t),Y(p.mean)):g.moveTo(X(p.t),Y(p.mean)));g.stroke()});
cv.onmousemove=ev=>hover(ev,cv,vis,S);cv.onmouseleave=()=>{document.getElementById("tip").style.display="none"}}
function hover(ev,cv,vis,S){const m=cv._m,r=cv.getBoundingClientRect();const px=ev.clientX-r.left;const x=m.x0+(px-m.L)/(m.W-m.L-m.R)*(m.x1-m.x0);const tip=document.getElementById("tip");
if(x<m.x0||x>m.x1){tip.style.display="none";return}const lines=[st.tm==="norm"?`進行 ${x.toFixed(2)}`:st.tm==="grasp"?`把持から ${x.toFixed(1)} s`:`t = ${x.toFixed(1)} s`];
for(const k of["human","robot"]){const s=S[k];if(!s.length)continue;let b=null,bd=1e9;s.forEach(p=>{const d=Math.abs(p.t-x);if(d<bd){bd=d;b=p}});if(b&&bd<(st.tm==="norm"?.02:.3))lines.push(`${k==="human"?"人":"ロボット"} 平均 ${b.mean.toFixed(1)} ± ${b.sd.toFixed(1)} (n=${b.n})`)}
if(st.mode!=="mean"&&vis.length<=6)vis.forEach(e=>{const a=seriesOf(e,m.j);const i=st.tm==="norm"?Math.round(x*(a.length-1)):st.tm==="grasp"?Math.round((x+TG(e))/D.dt):Math.round(x/D.dt);if(i>=0&&i<a.length)lines.push(`${e.id.replace(/^(tele|bean)_/,"").slice(9)} ${a[i].toFixed(1)}`)});
tip.textContent=lines.join("\n");tip.style.display="block";tip.style.left=ev.clientX+14+"px";tip.style.top=ev.clientY+14+"px"}
window.addEventListener("resize",draw);ctrls();buildList();drawArm();draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
