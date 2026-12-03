// Reference core transcribed from pinned T54; driver below uses JSON fixtures.
function edges(){const e=[];for(const w of [33,54]){for(let j=1;j<=20;j++)e.push([w+j,w+((j-1)%4?j-1:0)]);const tips=[4,8,12,16,20].map(j=>w+j);for(let i=0;i<tips.length;i++)for(let j=i+1;j<tips.length;j++)e.push([tips[i],tips[j]]);for(const j of tips)e.push([j,0]);for(const j of [0,11,12])e.push([w,j]);}e.push([33,54]);for(const j of [4,8,12,16,20])e.push([33+j,54+j]);return e;}
function makeClock(hz){let start=null,last=-Infinity,next=0;return {push(t){if(!Number.isFinite(t)||t<=last)throw Error('timestamps');last=t;if(start===null)start=t;const elapsed=t-start;if(elapsed*hz+1e-9<next)return false;next=Math.floor(elapsed*hz+1e-9)+1;return true;}}}
function makeFeatures({hz=16,mode='relation',maxNativeGap=.075,maxSampleGap=.15}={}){
 const K=104,E=edges(),FD=6*K+3*E.length+3;
 const clk=makeClock(hz);let start=null,lastNative=null,lastSample=null,prev=null,prevMask=null,intervalOK=new Uint8Array(K).fill(1),gap=false;
 return {FD,push(t,x,m,broken=null,globalBreak=false){
  if(start===null)start=t;
  if(globalBreak||lastNative!==null&&t-lastNative>maxNativeGap+1e-9)gap=true;
  lastNative=t;
  for(let k=0;k<K;k++)intervalOK[k]&=m[k]&&!(broken&&broken[k])?1:0;
  if(!clk.push(t))return null;
  const pos=new Float32Array(2*K),mask=Uint8Array.from(m,Boolean),v=new Float32Array(2*K),dm=new Uint8Array(K),rel=new Float32Array(2*E.length),pm=new Uint8Array(E.length);
  if(mode!=='nuisance')for(let k=0;k<K;k++)if(mask[k]){pos[2*k]=x[2*k];pos[2*k+1]=x[2*k+1];}
  const dt=lastSample===null?0:t-lastSample, continuous=lastSample!==null&&!gap&&dt<=maxSampleGap+1e-9;
  if(continuous)for(let k=0;k<K;k++)if(prevMask[k]&&mask[k]&&intervalOK[k]){dm[k]=1;for(let j=0;j<2;j++){const p=2*k+j;v[p]=Math.max(-20,Math.min(20,(pos[p]-prev[p])/dt));}}
  for(let i=0;i<E.length;i++){const [a,b]=E[i];if(mask[a]&&mask[b]){pm[i]=1;for(let j=0;j<2;j++)rel[2*i+j]=pos[2*a+j]-(mode==='relation'?pos[2*b+j]:0);}}
  const z=new Float32Array(FD);let at=0;for(const q of [pos,mask,v,dm,rel,pm,[Math.log1p(t-start),dt,Number(continuous)]]){z.set(q,at);at+=q.length;}
  prev=pos;prevMask=mask;lastSample=t;intervalOK.fill(1);gap=false;
  return z;
 }};
}
const fs=require('node:fs');const fixtures=JSON.parse(fs.readFileSync(0,'utf8'));const out=fixtures.map(q=>{const f=makeFeatures(q.config);const ix=[],z=[];for(let i=0;i<q.t.length;i++){const v=f.push(q.t[i],q.x[i].flat(),q.m[i],q.b[i],q.g[i]);if(v){ix.push(i);z.push(Array.from(v));}}return {ix,z};});process.stdout.write(JSON.stringify(out));
