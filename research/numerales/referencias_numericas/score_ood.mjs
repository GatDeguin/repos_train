import {readFileSync as read,writeFileSync as write} from "node:fs";
import path from "node:path";
import {createHash} from "node:crypto";
const [input,motorFile,weightFile,manifestName,output]=process.argv.slice(2);
const motor=read(motorFile), weights=read(weightFile);
const hash=b=>createHash('sha256').update(b).digest('hex');
if(hash(motor)!=='da4d6746d455bfb047718d559e8dcf997cd4ff8374d3671019ff8d25b12b5e93'||hash(weights)!=='1bd62c9fce2ece57119b07738375a61a6efc333380a0a4be9a403db8b3a01a06') throw new Error("Model hash mismatch");
const {Modelo,crearSeguidor}=await import('data:text/javascript;base64,'+motor.toString('base64'));
const model=new Modelo(JSON.parse(weights));
const items=JSON.parse(read(manifestName)).filter(r=>r.split==="development"&&!['sign_166','sign_464'].includes(r.id)).sort((a,b)=>a.id.localeCompare(b.id));
if(items.length!==14) throw new Error("Expected 14 monoview negatives");
const ungloved=['sign_093','sign_104','sign_133','sign_508'];
const rows=[];
for(const r of items){
  const d=JSON.parse(read(path.join(input,r.id+'.json')));
  const s=crearSeguidor(model,d.aspect),events=[];
  for(const f of d.frames){
    s.procesar(f.t,f,.6);
    if(s.nueva && s.detectada) events.push({value:+model.clases[s.detectada.idx],confidence:s.detectada.confianza,t:f.t});
  }
  rows.push({id:r.id,lexical_reference:r.label,source_sha256:d.source_sha256,stratum:ungloved.includes(r.id)?'single_ungloved':'historical_gloves_unverified',
    n_frames:d.frames.length,events,last_emitted:events.at(-1)?.value??null,
    display_at_final_frame:s.detectada?+model.clases[s.detectada.idx]:null,final_clip_s:d.frames.at(-1).t,extract_seconds:d.seconds});
}
function summarize(rows){
  return {n:rows.length,clips_with_any:rows.filter(r=>r.events.length>0).length,abstained_entire_clip:rows.filter(r=>!r.events.length).length,clips_with_final_display:rows.filter(r=>r.display_at_final_frame!==null).length,events:rows.reduce((s,r)=>s+r.events.length,0)};
}
const report={weights_sha:hash(weights),motor_sha:hash(motor),summaries:{all:summarize(rows),single_ungloved:summarize(rows.filter(r=>r.stratum==='single_ungloved')),historical_gloves_unverified:summarize(rows.filter(r=>r.stratum!=='single_ungloved'))},rows};
write(output,JSON.stringify(report,null,2));console.log(report.summaries);
