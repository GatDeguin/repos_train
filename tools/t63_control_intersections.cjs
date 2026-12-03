"use strict";
function robust(log){
 const rows=log.split(/\r?\n/).map(l=>l.match(/\bT62_RESULT (\{.*\})\s*$/)).filter(Boolean).map(m=>JSON.parse(m[1]));
 const by=new Map(rows.map(r=>[[r.arm,r.seed,r.condition].join(":"),r]));
 const seeds=[621203,621204],arms=["context","units","hist","units_raw"],controls=["static","reverse","shuffle","track_shuffle","zero"],thresholds=[1e-6,.01,.1];
 const mk=(a,s,c)=>by.get([a,s,c].join(":"));
 function p(r,t){return new Set(r.pair_rows.filter(p=>p.admitted&&Math.min(Math.fround(p.scores[0][0]-p.scores[0][1]),Math.fround(p.scores[1][1]-p.scores[1][0]),Math.fround(p.scores[0][0]-p.scores[1][0]),Math.fround(p.scores[1][1]-p.scores[0][1]))>t).map(p=>p.pair));}
 const intersection=(a,b)=>new Set([...a].filter(x=>b.has(x)));
 let checks=0;const check=(v,m)=>{if(!v)throw Error(m);checks++};
 const result=[];
 for(const a of arms)for(const t of thresholds){
   const q=seeds.map(s=>{
      const o=p(mk(a,s,"original"),t),hard=p(mk(a,s,"hard_units"),t),n=p(mk("nuisance",s,"original"),t);
      const ctl=controls.map(c=>p(mk(a,s,c),t));const union=new Set([...n,...ctl.flatMap(x=>[...x])]);
      const exclusive=new Set([...o].filter(x=>!union.has(x)));
      if(t===thresholds[0])check(o.size===mk(a,s,"original").strict,"strict mismatch");
      return {s,o,hard,exclusive,counts:{seed:s,original:o.size,hard:hard.size,original_and_hard:intersection(o,hard).size,exclusive_original_vs_all_controls_and_nuisance:exclusive.size}};
   });
   result.push({arm:a,t,by_seed:q.map(r=>r.counts),strict_both_seeds:intersection(q[0].o,q[1].o).size,hard_both_seeds:intersection(q[0].hard,q[1].hard).size,exclusive_both_seeds:intersection(q[0].exclusive,q[1].exclusive).size});
 }
 const ties=rows.filter(r=>r.condition==="uniform_units"&&r.arm!=="context").map(r=>({arm:r.arm,seed:r.seed,evidence:r.mean_abs_evidence,strict:r.strict,admitted:r.admitted,token_hits:r.top_k_caption_occurrence}));
 for(const r of ties)check(r.evidence===0&&r.strict===0,"zero evidence gate");
 return {checks,result,ties,scope:"Descriptive intersection of pair score decisions, not independent replications. A control can retain genuine information; original-exclusive is a conservative diagnostic only. Thresholds fixed by T63 auditor, not used for selection. Token ranks on centered signed evidence do not establish lexical prediction; tied zero evidence receives arbitrary top-k credit."};
}
if(require.main===module){console.log(JSON.stringify(robust(require("node:fs").readFileSync(process.argv[2],"utf8")),null,2))}
module.exports={robust};
