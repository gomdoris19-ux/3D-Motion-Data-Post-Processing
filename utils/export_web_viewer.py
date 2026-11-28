"""설치 없이 더블클릭으로 여는 비교 뷰어(HTML 한 파일)를 만든다.

compare_viewer.py(viser)와 같은 구성: raw / 제공 방법 / E4 / E9 / 최종을 나란히 재생한다.
데이터(npy)를 파일 안에 넣으므로 Python·인터넷 없이 브라우저만 있으면 된다. 원본 영상 패널은 없다.

실행 (어느 폴더에서든):
    python utils/export_web_viewer.py            # → web_viewer/MotionCompare_viewer.html
들어가는 데이터: 기존 영상(5개 버전) + 일반화 테스트(E10) 영상(raw / 제공 / 최종, 있으면)
"""
import base64
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web_viewer", "MotionCompare_viewer.html")

VERS = [("raw", "1. raw (BlazePose)", "d94040"), ("target", "2. 제공 방법", "8c8c8c"),
        ("refined_e4", "3. E4 (점프 복원)", "2673d9"), ("refined_e9", "4. E9 (+팔 깊이)", "d9800d"),
        ("refined_final", "5. 최종 (팔 + 스무딩)", "33a640")]
DATASETS = [
    ("기존 영상 (점프 스쿼트, 342프레임)", "How_to_Do_Squat_Jumps_(Full_Depth)", "data/processed",
     "data/output/tables/e1_frame_labels.csv", "data/raw_keypoints"),
    ("일반화 테스트 E10 (다른 영상, 585프레임)", "Jump_Squats", "data/processed/test",
     "data/processed/test/Jump_Squats_labels.csv", "data/test_keypoints"),
]


def b64_mm(a):
    """좌표를 mm 단위 int16으로 줄여 base64로 (1 mm 반올림, 화면 비교에는 충분)"""
    q = np.clip(np.round(np.asarray(a, float) * 1000), -32768, 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode()


def jumps_from_labels(lab):
    """compare_viewer.py와 같은 규칙: 회차별 최고점(공중 구간 2D 골반 최고)과 스쿼트 최저점(이륙 전 최저)"""
    out = {}
    st, rp, hh = lab["state"].values, lab["rep"].values, lab["hip_height_m"].values
    for r in sorted(set(rp) - {0}):
        fr = np.flatnonzero(rp == r)
        air = fr[st[fr] == "airborne"]
        if len(air):
            pre = fr[fr < air[0]]
            out[int(r)] = [int(air[np.argmax(hh[air])]), int(pre[np.argmin(hh[pre])]) if len(pre) else int(air[0])]
    return out


datasets = []
for title, base, d, lab_path, meta_dir in DATASETS:
    vs = []
    for key, label, col in VERS:
        p = os.path.join(ROOT, d, f"{base}_{key}.npy")
        if os.path.exists(p):
            a = np.load(p)
            vs.append({"label": label, "color": "#" + col, "data": b64_mm(a), "T": int(a.shape[0])})
    if not vs:
        continue
    meta = os.path.join(ROOT, meta_dir, f"{base}_meta.json")
    fps = float(json.load(open(meta, encoding="utf-8"))["fps"]) if os.path.exists(meta) else 30.0
    lab_full = os.path.join(ROOT, lab_path)
    ds = {"title": title, "fps": fps, "T": vs[0]["T"], "versions": vs, "state": [], "rep": [], "jumps": {}}
    if os.path.exists(lab_full):
        lab = pd.read_csv(lab_full)
        ds["state"] = lab["state"].tolist()
        ds["rep"] = [int(x) for x in lab["rep"]]
        ds["jumps"] = jumps_from_labels(lab)
    datasets.append(ds)
    print(f"{title}: {len(vs)} versions, T={ds['T']}, fps={fps:.3f}, reps={list(ds['jumps'])}")

TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>3D 모션 후처리 비교 뷰어</title>
<style>
 html,body{margin:0;height:100%;font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif;background:#fafbfc;color:#1f2933;overflow:hidden}
 #bar{position:absolute;top:0;left:0;right:0;padding:8px 12px;background:#ffffffee;border-bottom:1px solid #d5dde0;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;font-size:14px;z-index:2}
 #bar button{font:inherit;padding:4px 10px;border:1px solid #0e7c7b;background:#fff;color:#0e7c7b;border-radius:5px;cursor:pointer}
 #bar button:hover{background:#eef3f3} #bar button.on{background:#0e7c7b;color:#fff}
 #bar select{font:inherit;padding:3px}
 #slider{width:260px} .grp{display:flex;gap:6px;align-items:center}
 #info{font-weight:bold;min-width:250px}
 #vers label{margin-right:8px;white-space:nowrap} #vers span{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:3px}
 #help{position:absolute;left:12px;bottom:10px;font-size:13px;color:#3e4c59;background:#ffffffcc;padding:6px 10px;border-radius:6px}
 canvas{position:absolute;top:0;left:0}
</style></head><body>
<div id="bar">
 <div class="grp"><select id="ds"></select></div>
 <div class="grp"><button id="play">일시정지</button><input id="slider" type="range" min="0" value="0"><span id="info"></span></div>
 <div class="grp">속도 <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></div>
 <div class="grp">회차 <select id="rep"></select><button id="gApex">점프 최고점</button><button id="gBottom">스쿼트 최저점</button></div>
 <div class="grp">시점 기준 <select id="focus"></select><button id="vFront">정면</button><button id="vSide">옆</button><button id="vTop">위</button><button id="vAll">전체</button></div>
 <div class="grp" id="vers"></div>
</div>
<canvas id="cv"></canvas>
<div id="help">왼팔 = <b style="color:#00c8e6">청록</b>, 오른팔 = <b style="color:#e626cc">자홍</b> · 드래그: 회전 · 오른쪽 드래그/Shift+드래그: 이동 · 휠: 확대 · Space: 재생/정지 · ←/→: 한 프레임</div>
<script>
const DATA = __DATA__;
const BODY=[[11,12],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,29],[29,31],[28,30],[30,32],[27,31],[28,32],[0,11],[0,12]];
const LARM=[[11,13],[13,15],[15,17],[15,19],[15,21],[17,19]], RARM=[[12,14],[14,16],[16,18],[16,20],[16,22],[18,20]];
const SPACING=1.1, FOV=45*Math.PI/180;
const $=id=>document.getElementById(id), cv=$("cv"), ctx=cv.getContext("2d");
let D, seqs, show, frame=0, playing=true, acc=0, last=performance.now();
const cam={tx:0,ty:0.7,tz:0,yaw:0,pitch:Math.atan2(0.9,4.5),dist:Math.hypot(0.9,4.5)};

function decode(b64,T){const bin=atob(b64),n=bin.length/2,out=new Float32Array(n);
  for(let i=0;i<n;i++){let v=bin.charCodeAt(2*i)|(bin.charCodeAt(2*i+1)<<8);if(v>32767)v-=65536;out[i]=v/1000;}return out;}
function P(s,f,j){const o=(f*33+j)*3;return [s[o],s[o+1],s[o+2]];}
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]], add=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]], mul=(a,k)=>[a[0]*k,a[1]*k,a[2]*k];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2], cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>{const l=Math.hypot(...a)||1;return mul(a,1/l)}, mid=(a,b)=>mul(add(a,b),0.5);
const dx=i=>(i-(D.versions.length-1)/2)*SPACING;

function load(k){
  D=DATA[k]; seqs=D.versions.map(v=>decode(v.data,v.T)); show=D.versions.map(()=>true); frame=0;
  $("slider").max=D.T-1;
  $("vers").innerHTML=D.versions.map((v,i)=>`<label><input type="checkbox" checked data-i="${i}"><span style="background:${v.color}"></span>${v.label}</label>`).join("");
  $("vers").querySelectorAll("input").forEach(c=>c.onchange=e=>{show[+e.target.dataset.i]=e.target.checked;});
  $("focus").innerHTML=D.versions.map((v,i)=>`<option value="${i}" ${i==D.versions.length-1?"selected":""}>${v.label}</option>`).join("");
  const reps=Object.keys(D.jumps); $("rep").innerHTML=reps.map(r=>`<option>${r}</option>`).join("");
  ["rep","gApex","gBottom"].forEach(id=>$(id).disabled=!reps.length);
  overview();
}
function setFrame(f){frame=Math.max(0,Math.min(D.T-1,f));$("slider").value=frame;}
function setPlay(p){playing=p;$("play").textContent=p?"일시정지":"재생";$("play").classList.toggle("on",!p);}

function lookFrom(pos,target){const d=sub(pos,target);cam.tx=target[0];cam.ty=target[1];cam.tz=target[2];
  cam.dist=Math.hypot(...d);cam.pitch=Math.asin(Math.max(-1,Math.min(1,d[1]/cam.dist)));cam.yaw=Math.atan2(d[0],d[2]);}
function overview(){const w=D.versions.length*SPACING;lookFrom([0,1.6,Math.max(4.5,w*1.05)],[0,0.7,0]);}
function bodyView(kind){
  const i=+$("focus").value, s=seqs[i], f=frame, off=[dx(i),0,0];
  const p=j=>add(P(s,f,j),off), sh=mid(p(11),p(12)), hip=mid(p(23),p(24));
  const up=norm(sub(sh,hip)); let right=sub(p(12),p(11)); right=norm(sub(right,mul(up,dot(right,up))));
  let fwd=norm(cross(right,up)); if(dot(sub(p(0),sh),fwd)<0)fwd=mul(fwd,-1);
  const t=sub(sh,[0,0.45,0]);
  if(kind=="front")lookFrom(add(t,mul(fwd,3.0)),t);
  else if(kind=="side")lookFrom(add(t,mul(right,-3.0)),t);
  else lookFrom(add(add(t,[0,3.2,0]),mul(fwd,0.08)),t);
}

function camBasis(){const cp=Math.cos(cam.pitch);const pos=[cam.tx+cam.dist*cp*Math.sin(cam.yaw),cam.ty+cam.dist*Math.sin(cam.pitch),cam.tz+cam.dist*cp*Math.cos(cam.yaw)];
  const fw=norm(sub([cam.tx,cam.ty,cam.tz],pos)); let r=cross(fw,[0,1,0]); if(Math.hypot(...r)<1e-6)r=[1,0,0]; r=norm(r); const u=cross(r,fw);
  return {pos,fw,r,u,f:0.5*cv.height/Math.tan(FOV/2)};}
function proj(B,p){const v=sub(p,B.pos),z=dot(v,B.fw);if(z<0.05)return null;return [cv.width/2+B.f*dot(v,B.r)/z,cv.height/2-B.f*dot(v,B.u)/z,z];}
function line(B,a,b,col,w){const A=proj(B,a),C=proj(B,b);if(!A||!C)return;ctx.strokeStyle=col;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(A[0],A[1]);ctx.lineTo(C[0],C[1]);ctx.stroke();}

function draw(){
  const dpr=window.devicePixelRatio||1;
  if(cv.width!=innerWidth*dpr||cv.height!=innerHeight*dpr){cv.width=innerWidth*dpr;cv.height=innerHeight*dpr;cv.style.width=innerWidth+"px";cv.style.height=innerHeight+"px";}
  ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle="#fafbfc";ctx.fillRect(0,0,cv.width,cv.height);
  const B=camBasis(), s=dpr;
  const x0=dx(0)-1, x1=dx(D.versions.length-1)+1;
  for(let x=Math.ceil(x0*5)/5;x<=x1+1e-6;x+=0.2)line(B,[x,0,-1],[x,0,1],"#d0d5d9",1*s);
  for(let z=-1;z<=1+1e-6;z+=0.2)line(B,[x0,0,z],[x1,0,z],"#d0d5d9",1*s);
  const order=D.versions.map((v,i)=>i).filter(i=>show[i]).map(i=>{const c=add(P(seqs[i],frame,23),[dx(i),0,0]);return [i,dot(sub(c,B.pos),B.fw)]}).sort((a,b)=>b[1]-a[1]);
  for(const [i] of order){
    const s_=seqs[i], off=[dx(i),0,0], p=j=>add(P(s_,frame,j),off), col=D.versions[i].color;
    for(const [a,b] of BODY)line(B,p(a),p(b),col,3*s);
    for(const [a,b] of LARM)line(B,p(a),p(b),"#00c8e6",4*s);
    for(const [a,b] of RARM)line(B,p(a),p(b),"#e626cc",4*s);
    ctx.fillStyle=col;for(let j=0;j<33;j++){const q=proj(B,p(j));if(q){ctx.beginPath();ctx.arc(q[0],q[1],2.5*s,0,7);ctx.fill();}}
    const L=proj(B,[dx(i),-0.15,0.0]);if(L){ctx.font=`bold ${13*s}px "Malgun Gothic",sans-serif`;ctx.textAlign="center";ctx.fillStyle="#1f2933";ctx.fillText(D.versions[i].label,L[0],L[1]);}
  }
  const st=D.state.length?D.state[frame]:"-", rp=D.rep.length?D.rep[frame]:0;
  $("info").textContent=`frame ${frame} / ${D.T-1} · ${(frame/D.fps).toFixed(2)} s · ${st}${rp?" · 회차 "+rp:""}`;
}
function tick(now){const dt=(now-last)/1000;last=now;
  if(playing){acc+=dt*D.fps*parseFloat($("speed").value);const n=Math.floor(acc);if(n>0){acc-=n;setFrame(frame+n>=D.T?0:frame+n);}}
  draw();requestAnimationFrame(tick);}

$("ds").innerHTML=DATA.map((d,k)=>`<option value="${k}">${d.title}</option>`).join("");
$("ds").onchange=e=>load(+e.target.value);
$("play").onclick=()=>setPlay(!playing);
$("slider").oninput=e=>{setPlay(false);setFrame(+e.target.value);};
$("gApex").onclick=()=>{setPlay(false);setFrame(D.jumps[$("rep").value][0]);};
$("gBottom").onclick=()=>{setPlay(false);setFrame(D.jumps[$("rep").value][1]);};
$("vFront").onclick=()=>bodyView("front");$("vSide").onclick=()=>bodyView("side");$("vTop").onclick=()=>bodyView("top");$("vAll").onclick=overview;
let drag=null;
cv.onmousedown=e=>{drag={x:e.clientX,y:e.clientY,pan:e.button==2||e.shiftKey};};
cv.oncontextmenu=e=>e.preventDefault();
window.onmouseup=()=>drag=null;
window.onmousemove=e=>{if(!drag)return;const ddx=e.clientX-drag.x,ddy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
  if(drag.pan){const B=camBasis(),k=cam.dist*0.0015;const m=add(mul(B.r,-ddx*k),mul(B.u,ddy*k));cam.tx+=m[0];cam.ty+=m[1];cam.tz+=m[2];}
  else{cam.yaw-=ddx*0.006;cam.pitch=Math.max(-0.2,Math.min(1.55,cam.pitch+ddy*0.006));}};
cv.onwheel=e=>{e.preventDefault();cam.dist=Math.max(0.5,Math.min(30,cam.dist*(1+Math.sign(e.deltaY)*0.08)));};
window.onkeydown=e=>{if(e.target.tagName=="SELECT")return;if(e.code=="Space"){e.preventDefault();setPlay(!playing);}
  if(e.code=="ArrowRight"){setPlay(false);setFrame(frame+1);} if(e.code=="ArrowLeft"){setPlay(false);setFrame(frame-1);}};
load(0);requestAnimationFrame(tick);
</script></body></html>
"""

os.makedirs(os.path.dirname(OUT), exist_ok=True)
html = TEMPLATE.replace("__DATA__", json.dumps(datasets, ensure_ascii=False))
open(OUT, "w", encoding="utf-8").write(html)
print("saved", OUT, f"{os.path.getsize(OUT) / 1e6:.2f} MB")
