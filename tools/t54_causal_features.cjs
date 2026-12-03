"use strict";
// T54 research-only online features. No learned parameters. No full-clip duration.
function edges(){const e=[];for(const w of [33,54]){for(let j=1;j<=20;j++)e.push([w+j,w+((j-1)%4?j-1:0)]);const tips=[4,8,12,16,20].map(j=>w+j);for(let i=0;i<tips.length;i++)for(let j=i+1;j<tips.length;j++)e.push([tips[i],tips[j]]);for(const j of tips)e.push([j,0]);for(const j of [0,11,12])e.push([w,j]);}e.push([33,54]);for(const j of [4,8,12,16,20])e.push([33+j,54+j]);return e;}

function makeClock(hz){if(!(Number.isFinite(hz)&&hz>0))throw Error("invalid Hz");let start=null,last=-Infinity,next=0;return {push(t){if(!Number.isFinite(t)||t<=last)throw Error("timestamps must strictly increase");last=t;if(start===null)start=t;const elapsed=t-start;if(elapsed*hz+1e-9<next)return false;next=Math.floor(elapsed*hz+1e-9)+1;return true;}}}

function makeFeatures({hz=16,mode="relation",maxNativeGap=.075,maxSampleGap=.15}={}){
 const K=104,E=edges(),FD=6*K+3*E.length+3;
 if(!["relation","raw","nuisance"].includes(mode)||!(maxNativeGap>0&&Number.isFinite(maxNativeGap)&&maxSampleGap>0&&Number.isFinite(maxSampleGap)))throw Error("invalid config");
 const clk=makeClock(hz);let start=null,lastNative=null,lastSample=null,prev=null,prevMask=null,intervalOK=new Uint8Array(K).fill(1),gap=false;
 return {FD,push(t,x,m,broken=null,globalBreak=false){
  if(!Number.isFinite(t)||lastNative!==null&&t<=lastNative||x.length!==2*K||m.length!==K||broken!==null&&broken.length!==K)throw Error("invalid frame");
  for(let k=0;k<K;k++)if((m[k]!==0&&m[k]!==1&&m[k]!==true&&m[k]!==false)||(m[k]&&(!Number.isFinite(x[2*k])||!Number.isFinite(x[2*k+1]))))throw Error("invalid observed coordinate or mask");
  if(start===null)start=t;
  if(globalBreak||lastNative!==null&&t-lastNative>maxNativeGap+1e-9)gap=true;
  lastNative=t;
  for(let k=0;k<K;k++)intervalOK[k]&=m[k]&&!(broken&&broken[k])?1:0;
  if(!clk.push(t))return null;
  const pos=new Float32Array(2*K),mask=Uint8Array.from(m,Boolean),v=new Float32Array(2*K),dm=new Uint8Array(K),rel=new Float32Array(2*E.length),pm=new Uint8Array(E.length);
  if(mode!=="nuisance")for(let k=0;k<K;k++)if(mask[k]){pos[2*k]=x[2*k];pos[2*k+1]=x[2*k+1];}
  const dt=lastSample===null?0:t-lastSample, continuous=lastSample!==null&&!gap&&dt<=maxSampleGap+1e-9;
  if(continuous)for(let k=0;k<K;k++)if(prevMask[k]&&mask[k]&&intervalOK[k]){dm[k]=1;for(let j=0;j<2;j++){const p=2*k+j;v[p]=Math.max(-20,Math.min(20,(pos[p]-prev[p])/dt));}}
  for(let i=0;i<E.length;i++){const [a,b]=E[i];if(mask[a]&&mask[b]){pm[i]=1;for(let j=0;j<2;j++)rel[2*i+j]=pos[2*a+j]-(mode==="relation"?pos[2*b+j]:0);}}
  const z=new Float32Array(FD);let at=0;for(const q of [pos,mask,v,dm,rel,pm,[Math.log1p(t-start),dt,Number(continuous)]]){z.set(q,at);at+=q.length;}
  if(at!==FD||!z.every(Number.isFinite))throw Error("feature contract failed");
  prev=pos;prevMask=mask;lastSample=t;intervalOK.fill(1);gap=false;
  return {timestamp:t,z};
 }};
}

function audit(m){
 let checks=0;const ck=(q,s)=>{if(!q)throw Error(s);checks++};
 const E=edges();ck(E.length===82,"edge graph");ck(makeFeatures().FD===873,"dimension");
 const n=104, all=new Uint8Array(n).fill(1), xs=i=>Float32Array.from({length:2*n},(_,j)=>Math.sin(i*.11+j*.03)), same=(a,b)=>a.length===b.length&&a.every((x,i)=>Object.is(x,b[i]));
 function replay(length,mode,modify=()=>{},opts={}){const f=makeFeatures({mode,...opts}),out=[];for(let i=0;i<length;i++){let x=xs(i),mask=all.slice(),b=new Uint8Array(n);modify(i,x,mask,b);const v=f.push(i/30,x,mask,b);if(v)out.push(v.z);}return out;}
 for(const hz of [8,16,30])for(const mode of ["relation","raw","nuisance"]){
  const a=replay(47,mode,()=>{},{hz}),b=replay(100,mode,(i,x,m)=>{if(i>=47){x.fill(77);m.fill(0)}},{hz});ck(a.length<=b.length&&a.every((v,i)=>same(v,b[i])),"prefix invariance");
  const f=makeFeatures({hz,mode});let out=[];for(const [l,r] of [[0,3],[3,22],[22,23],[23,47]])for(let i=l;i<r;i++){const v=f.push(i/30,xs(i),all);if(v)out.push(v.z);}ck(a.length===out.length&&a.every((v,i)=>same(v,out[i])),"chunk invariance");
 }
 const a=replay(90,"nuisance"),b=replay(90,"nuisance",(i,x)=>x.fill(i*99));ck(a.every((v,i)=>same(v,b[i])),"nuisance geometry invariance");
 const c=replay(90,"relation"),d=replay(90,"relation",(i,x)=>x.fill(i*99));ck(c.some((v,i)=>!same(v,d[i])),"positive geometry sensitivity");
 const e=replay(5,"relation",(i,x,m)=>{if(i===1){m[0]=0;x[0]=NaN;x[1]=Infinity}});ck(e[1][5*n]===0&&e[1][3*n]===0,"intervening native absence blocks derivative");
 const f=replay(5,"relation",(i,x,m,b)=>{if(i===1)b[0]=1});ck(f[1][5*n]===0&&f[1][5*n+1]===1,"identity break blocks only affected point");
 const g=makeFeatures();g.push(0,xs(0),all);const h=g.push(.2,xs(6),all);ck(h.z.slice(5*n,6*n).every(x=>x===0)&&h.z[872]===0,"missing native interval blocks velocity");
 const q=makeFeatures();q.push(0,xs(0),all);let failed=false;try{q.push(0,xs(1),all)}catch{failed=true}ck(failed,"duplicate rejection");
 const x0=xs(0),x1=xs(0);x1[0]=NaN;x1[1]=Infinity;const mask=all.slice();mask[0]=0;
 ck(same(makeFeatures().push(0,x0,mask).z,makeFeatures().push(0,x1,mask).z),"unobserved garbage ignored");
 ck(makeFeatures().push(0,xs(0),all).z.slice(5*n,6*n).every(x=>x===0),"first frame no velocity");
 const oldFraction=(t,d)=>t/d;ck(oldFraction(1,2)!==oldFraction(1,4),"old normalized clock depends on unknown future length");
 ck(Math.log(2)!==Math.log(4),"old log duration differs even first frame");
 const clocks={};ck(m.rows.length===612&&new Set(m.rows.map(r=>r.video_ref)).size===43&&m.rows.every(r=>r.split==="train"),"manifest");
 for(const hz of [8,16,30]){
  let count=0,maxGap=0,maxInterval=0,clips=0,missed=0,oldClockLeak=0;
  for(const r of m.rows){const n=Number(r.n_frames),fps=Number(r.fps),clk=makeClock(hz);let prev=-1,priorCount=0;
   for(let i=0;i<n;i++)if(clk.push(i/fps)){count++;priorCount++;if(prev>=0){maxGap=Math.max(maxGap,(i-prev)/fps);maxInterval=Math.max(maxInterval,i-prev);}prev=i;}
   ck(priorCount===Math.min(n,Math.floor((n-1)*hz/fps+1e-9)+1),"physical sample count");
   if(prev<n-1)missed++;if(n>1)oldClockLeak++;clips++;
  }
  clocks[hz]={samples:count,max_gap_seconds:maxGap,max_gap_native_frames:maxInterval,clips,clips_final_native_not_selected:missed,clips_old_clock_depends_on_total_length:oldClockLeak};
 }
 return {checks,feature_dim:873,edges:82,clocks,scope:"synthetic feature contracts and real FIT clock metadata only; no geometry from real clips, learned weights or camera; continuity is observed-mask and caller-break contract, not verified physical hand identity"};
}
module.exports={edges,makeClock,makeFeatures,audit};
if(require.main===module){const fs=require("node:fs");console.log(JSON.stringify(audit(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2));}
