// Usage: node audit_t63_residual.cjs producer.log > audit.json
const fs=require("node:fs");
function audit(raw){
 const tags={};for(const l of raw.split("\n")){const m=l.match(/(T63_(?:PROTOCOL|SUPPORT|CAL|FROZEN|ALL_FROZEN|RESULT|COMPLETE)) (\{.*\})\s*$/);if(m)(tags[m[1]]??=[]).push(JSON.parse(m[2]));}
 let checks=0;const req=(x,w)=>{if(!x)throw Error(w);checks++};
 const p=tags.T63_PROTOCOL[0],sup=tags.T63_SUPPORT[0],all=tags.T63_ALL_FROZEN[0],complete=tags.T63_COMPLETE[0];req(complete.models===6&&complete.official_test_opened===false&&complete.promotion===false,"completion");req(all.models===6&&all.holdout_geometry_opened===false,"freeze");req(tags.T63_CAL.length===30&&tags.T63_FROZEN.length===6&&tags.T63_RESULT.length===42,"denominators");
 for(const a of ["fit","cal","holdout"]){req(new Set(p.recording_hashes[a]).size===p.recordings[a],"groups");for(const b of ["fit","cal","holdout"].filter(b=>b!==a))req(!p.recording_hashes[a].some(x=>p.recording_hashes[b].includes(x)),"disjoint")}
 const sets={},metrics={},decomp={},frozen={};
 for(const a of p.arms)for(const s of p.seeds){const h=tags.T63_CAL.filter(x=>x.arm===a&&x.seed===s);req(h.length===p.epochs,"epochs");const f=tags.T63_FROZEN.find(x=>x.arm===a&&x.seed===s);const best=[...h].sort((x,y)=>y.strict-x.strict||x.loss-y.loss||x.epoch-y.epoch)[0];req(f.epoch===best.epoch,"select");req(new Set(tags.T63_FROZEN.filter(x=>x.seed===s).map(x=>x.initial_sha256)).size===1,"init");frozen[a+"/"+s]=f}
 for(const z of tags.T63_RESULT){const key=[z.arm,z.seed,z.condition].join("/");req(!(key in metrics),"duplicate");req(z.pairs===p.pairs.holdout,"pairs");
 if(z.condition==="empty"){req(z.strict===0&&z.assigned===0&&z.coverage===0&&z.abstained===60&&z.no_forward,"empty");metrics[key]={strict:0,assigned:0,coverage:0};continue;}
 let strict=[],assign=[],ties=[],wrong=[],rec={},supported=0,admitted=0;let I=[],R=[],C=[],identity=0;
 req(z.pair_rows.length===30,"matrix count");
 for(let i=0;i<z.pair_rows.length;i++){const q=z.pair_rows[i];req(q.pair===i,"index");const [[a,b],[c,d]]=q.scores;req([a,b,c,d].every(Number.isFinite),"finite");req(!q.admitted||q.supported,"support");const gaps=[a-b,d-c,a-c,d-b],m=(a+d-b-c)/2,ii=(a+d-b-c)/4,rr=(a+b-c-d)/4,cc=(a+c-b-d)/4;identity=Math.max(identity,Math.abs(Math.min(...gaps)-2*(ii-Math.max(Math.abs(rr),Math.abs(cc)))));const good=q.admitted&&gaps.every(t=>t>1e-6),win=q.admitted&&m>1e-6,tie=q.admitted&&Math.abs(m)<=1e-6,lose=q.admitted&&m< -1e-6;
 if(good)strict.push(i);if(win)assign.push(i);if(tie)ties.push(i);if(lose)wrong.push(i);supported+=Number(q.supported);admitted+=Number(q.admitted);const k=rec[q.recording]??={pairs:0,supported:0,admitted_pairs:0,strict:0,assigned:0,ties:0};k.pairs++;k.supported+=Number(q.supported);k.admitted_pairs+=Number(q.admitted);k.strict+=Number(good);k.assigned+=Number(win);k.ties+=Number(tie);
 if(q.admitted){I.push(ii);R.push(Math.abs(rr));C.push(Math.abs(cc));}}
 req(identity<1e-12,"interaction identity");for(const [k,v] of Object.entries({strict:strict.length,assigned:assign.length,ties:ties.length,wrong:wrong.length,supported,admitted_pairs:admitted}))req(z[k]===v,key+"/"+k);
 for(const [k,v] of Object.entries(rec))for(const [f,n] of Object.entries(v))req(z.by_recording[k][f]===n,"by rec");
 req(assign.length+ties.length+wrong.length===admitted,"partition");req(z.admitted+z.abstained===60&&Math.abs(z.coverage-z.admitted/60)<1e-12,"coverage");
 const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
 sets[key]=strict;metrics[key]={strict:strict.length,assigned:assign.length,ties:ties.length,wrong:wrong.length,admitted_pairs:admitted,coverage:z.coverage,unit_effective_count:z.unit_effective_count,top_k:z.top_k_caption_occurrence,intervention:z.intervention,by_recording:rec};
 decomp[key]={mean_interaction:mean(I),mean_abs_row_bias:mean(R),mean_abs_column_bias:mean(C),max_identity_error:identity,assignment_only:assign.length-strict.length};
 if(z.arm!=="baseline"&&z.condition==="zero"||z.arm==="motion_residual"&&z.condition==="static"){req(z.pair_rows.every(x=>x.scores.flat().every(t=>t===0)),"exact residual zero");req(ties.length===admitted&&strict.length===0,"all ties");}}
 const comparisons={};for(const a of p.arms)for(const s of p.seeds){let k=a+"/"+s;const o=sets[k+"/original"];const controls=["static","reverse","shuffle","track_shuffle","zero"];const unique=o.filter(i=>controls.every(c=>!sets[k+"/"+c].includes(i)));comparisons[k]={original:o.length,controls:Object.fromEntries(controls.map(c=>[c,sets[k+"/"+c].length])),exclusive:unique.length,exclusive_indices:unique};}
 const both={};for(const a of p.arms){const [s,t]=p.seeds.map(s=>comparisons[a+"/"+s]);both[a]={exclusive_both:s.exclusive_indices.filter(i=>t.exclusive_indices.includes(i)).length}}
 return {run:47124228988,job:144316092706,producer:"fb2052d9a86fc1657cc95211bd5384420e5ddc24",scope:"real historical LSA-T; weak caption association, no new inference or free translation",log_characters:raw.length,checks,matrices:Object.keys(sets).length*30,protocol:{pairs:p.pairs,recordings:p.recordings,excluded_groups:p.excluded_T30_CAL_T60_and_T62_CAL_holdout_groups},frozen,metrics,decomp,comparisons,both,decision:"No promotion. Zero-geometry and static cancellation are structural, not semantic validation."};
}
console.log(JSON.stringify(audit(fs.readFileSync(process.argv[2],"utf8")),null,2));
