import fs from "node:fs";
import path from "node:path";
import {performance} from "node:perf_hooks";
import {createHash} from "node:crypto";
const [inputDir,motorPath,weightsPath,outputPath]=process.argv.slice(2);
const source=fs.readFileSync(motorPath);
const weights=fs.readFileSync(weightsPath);
const hash=(data)=>createHash('sha256').update(data).digest('hex');
const expectedMotor="da4d6746d455bfb047718d559e8dcf997cd4ff8374d3671019ff8d25b12b5e93",expectedWeights="1bd62c9fce2ece57119b07738375a61a6efc333380a0a4be9a403db8b3a01a06";
if(hash(source)!==expectedMotor || hash(weights)!==expectedWeights) throw new Error("Upstream source/weights hash mismatch");
const {Modelo,crearSeguidor}=await import('data:text/javascript;base64,'+source.toString('base64'));
const model=new Modelo(JSON.parse(weights));
const controls=["clean","empty","static","shuffle","reverse","mask_only"];
function transform(xs, mode) {
  if(mode==="empty" || mode==="mask_only"){
    return xs.map(f=>({manos:Array.from({length:2},()=>Array.from({length:21},()=>[0,0,0])),cuerpo:[[0,0],[0,0],[0,0]],presente:mode==="empty"?[false,false]:f.presente,cuerpo_ok:mode!=="empty"&&f.cuerpo_ok}));
  }
  if(mode==="static") return xs.map(()=>xs[Math.floor(xs.length/2)]);
  if(mode==="reverse") return xs.toReversed();
  if(mode==="shuffle") {
    let state=0x91f61d3e;
    const out=[...xs];
    for(let i=out.length-1;i>0;i--){
      state=(Math.imul(1664525,state)+1013904223)>>>0;
      const j=Math.floor(state/4294967296*(i+1));
      [out[i],out[j]]=[out[j],out[i]];
    }
    return out;
  }
  return xs;
}
function score(data, mode) {
  const tracker=crearSeguidor(model,data.aspect);
  const frames=transform(data.frames,mode);
  const events=[];
  const start=performance.now();
  for(let i=0;i<frames.length;i++){
    const time=data.frames[i].t;
    tracker.procesar(time,frames[i],0.6);
    if(tracker.nueva && tracker.detectada) {
      const means=new Float32Array(model.clases.length);
      for(const row of tracker.recientes) for(let k=0;k<means.length;k++) means[k]+=row[k]/tracker.recientes.length;
      const top=Array.from(means.keys()).sort((a,b)=>means[b]-means[a]||a-b).map(k=>+model.clases[k]);
      const label=+model.clases[tracker.detectada.idx];
      if(label!==top[0]) throw new Error("Upstream event disagrees with its own recent probability average");
      events.push({time,label,confidence:tracker.detectada.confianza,ranked:top});
    }
  }
  return {frames:frames.length,elapsed_ms:performance.now()-start,events};
}
function summary(rows) {
  const first=rows.map(r=>r.events[0]?.label??null);
  const hits=k=>rows.reduce((n,r)=>n+(r.events[0]?.ranked.slice(0,k).includes(r.target)?1:0),0);
  const per_class=Object.fromEntries(rows.map((r,i)=>{
    const truePositive=+(first[i]===r.target),predicted=first.filter(x=>x===r.target).length;
    return [r.target,{n:1,first:first[i],top1:truePositive,emitted:!!r.events.length,f1:2*truePositive/(1+predicted)}];
  }));
  const cov=first.filter(x=>x!==null).length;
  return {n:rows.length,top1:hits(1),top3:hits(3),top5:hits(5),accepted:cov,abstentions:rows.length-cov,conditional_accuracy:cov?hits(1)/cov:null,
    macro_f1:Object.values(per_class).reduce((s,c)=>s+c.f1,0)/rows.length,
    strict_one_correct_distinct:rows.filter(r=>r.events.length&&r.events.every(e=>e.label===r.target)).length,
    models_ms:rows.reduce((s,r)=>s+r.elapsed_ms,0),frames:rows.reduce((s,r)=>s+r.frames,0),per_class};
}
const rows=Object.fromEntries(controls.map(c=>[c,[]]));
const extract=[];
for(let value=1;value<=10;value++){
  const file=path.join(inputDir,value+".json"),sample=JSON.parse(fs.readFileSync(file));
  extract.push({target:value,source_sha:sample.source_sha256,seconds:sample.seconds,frames:sample.frames.length,handframes:sample.frames.filter(f=>f.presente.some(Boolean)).length,bodyframes:sample.frames.filter(f=>f.cuerpo_ok).length});
  for(const mode of controls) rows[mode].push({target:value,...score(sample,mode)});
}
const summaryByControl=Object.fromEntries(controls.map(c=>[c,summary(rows[c])]));
fs.writeFileSync(outputPath,JSON.stringify({motor_sha:hash(source),weights_sha:hash(weights),node:process.version,extract,summary:summaryByControl,rows,peak_rss_kib:process.resourceUsage().maxRSS},null,2));
