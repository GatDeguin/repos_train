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
const data=new Map([2,3].map(v=>[v,JSON.parse(fs.readFileSync(path.join(inputDir,"horas_"+v+".json")))]));
const results={};
for(const mode of [...controls,'wrong_source']){
  const rows=[];
  for(const value of [2,3]){
    const sample=data.get(mode==='wrong_source'?5-value:value);
    const result=score(sample,mode==='wrong_source'?'clean':mode);
    const event=result.events[0];const ranked=event?.ranked??[];
    const ten=ranked.filter(k=>k>=1&&k<=10),two=ranked.filter(k=>k===2||k===3);
    rows.push({target:value,emitted:event?.label??null,time:event?.time??null,confidence:event?.confidence??null,emissions:result.events.length,choice10:ten[0]??null,rank10:ten.includes(value)?ten.indexOf(value)+1:null,choice2:two[0]??null,ms:result.elapsed_ms});
  }
  results[mode]={n:rows.length,emitted:rows.filter(r=>r.emitted!==null).length,stock_hits:rows.filter(r=>r.emitted===r.target).length,binary_hits:rows.filter(r=>r.choice2===r.target).length,ten_hits:rows.filter(r=>r.choice10===r.target).length,rows};
}
fs.writeFileSync(outputPath,JSON.stringify({source_sha256:hash(source),weights_sha256:hash(weights),results},null,2));
