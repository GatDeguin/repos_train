// Run: node audit_t62_pair_matrices.cjs /path/to/producer.log > audit.json
const fs=require("node:fs");
function audit(raw){
const tags={};for(const line of raw.split("\n")){const m=line.match(/T62_(PROTOCOL|SUPPORT|SMOKE|CAL|FROZEN|ALL_FROZEN|RESULT|COMPLETE) (\{.*\})\s*$/);if(m)(tags[m[1]]??=[]).push(JSON.parse(m[2]));}
let checks=0;function req(x,why){if(!x)throw Error(why);checks++;}
const arms=["context","units","hist","units_raw","nuisance"],seeds=[621203,621204],controls=["static","reverse","shuffle","track_shuffle","zero"];
req(tags.COMPLETE?.length===1&&tags.COMPLETE[0].models===10&&tags.COMPLETE[0].official_test_opened===false,"completion");req(tags.PROTOCOL?.length===1&&tags.SUPPORT?.length===1&&tags.ALL_FROZEN?.length===1,"protocol");
const p=tags.PROTOCOL[0],support=tags.SUPPORT[0];req(p.pairs.fit===240&&p.pairs.cal===36&&p.pairs.holdout===36,"denominators");req(tags.ALL_FROZEN[0].models===10&&tags.ALL_FROZEN[0].holdout_geometry_opened===false,"freeze");
for(const a of ["fit","cal","holdout"]){req(p.recording_hashes[a].length===p.pairs[a],"group membership counts");req(new Set(p.recording_hashes[a]).size===p.recordings[a],"group count");for(const b of ["fit","cal","holdout"].filter(b=>b!==a))req(!p.recording_hashes[a].some(x=>p.recording_hashes[b].includes(x)),"recording separation");}
req(tags.CAL?.length===50&&tags.FROZEN?.length===10&&tags.RESULT?.length===82,"complete matrix");
const dict={},sets={},by={},summaries={}; const eps=1e-6;
for(const arm of arms)for(const seed of seeds){const h=tags.CAL.filter(x=>x.arm===arm&&x.seed===seed);req(h.length===5&&h.map(x=>x.epoch).join()==="1,2,3,4,5","CAL history");const best=[...h].sort((a,b)=>b.strict-a.strict||a.loss-b.loss||a.epoch-b.epoch)[0];const f=tags.FROZEN.find(x=>x.arm===arm&&x.seed===seed);req(f.epoch===best.epoch,"CAL selection");req(new Set(tags.FROZEN.filter(x=>x.seed===seed).map(x=>x.initial_sha256)).size===1,"same init");}
for(const a of tags.RESULT){
 const key=[a.arm,a.seed,a.condition].join("/");req(!(key in dict),"unique result");dict[key]=a;req(a.pairs===36,"fixed pairs");
 if(a.condition==="empty"){req(a.strict===0&&a.assigned===0&&a.coverage===0&&a.abstained===72&&a.no_forward,"empty");continue;}
 req(a.pair_rows?.length===36&&new Set(a.pair_rows.map(x=>x.pair)).size===36,"pair rows");let counts={strict:0,assigned:0,ties:0,wrong:0,supported:0,admitted_pairs:0}, rec={},good=[];let margins=[];
 for(let i=0;i<36;i++){const x=a.pair_rows[i];req(x.pair===i,"row order");const [[aa,ab],[ba,bb]]=x.scores;req([aa,ab,ba,bb].every(Number.isFinite),"finite");req(!x.admitted||x.supported,"admission subset");const gs=[aa-ab,bb-ba,aa-ba,bb-ab],margin=(gs[0]+gs[1])/2;const strict=x.admitted&&gs.every(t=>t>eps),win=x.admitted&&margin>eps,tie=x.admitted&&Math.abs(margin)<=eps,wrong=x.admitted&&margin< -eps;let v=rec[x.recording]??={pairs:0,supported:0,admitted_pairs:0,strict:0,assigned:0,ties:0};v.pairs++;for(const [k,z] of Object.entries({supported:x.supported,admitted_pairs:x.admitted,strict,assigned:win,ties:tie,wrong})){counts[k]+=Number(z);if(k!=="wrong")v[k]+=Number(z);}if(strict)good.push(i);if(x.admitted)margins.push(margin);}
 // Float32 subtract can differ close to threshold. Actual receipts must agree.
 for(const [k,v] of Object.entries(counts))req(a[k]===v,key+" "+k);
 for(const [k,v] of Object.entries(rec))for(const [f,n] of Object.entries(v))req(a.by_recording[k][f]===n,"recording "+key);
 req(counts.assigned+counts.ties+counts.wrong===counts.admitted_pairs,"partition");
 req(a.admitted+a.abstained===72&&Math.abs(a.coverage-a.admitted/72)<1e-12,"clip coverage");
 req(a.supported===support.supported_pairs.holdout,"support");
 sets[key]=good;by[key]=rec;
 summaries[key]={strict:a.strict,assigned:a.assigned,ties:a.ties,wrong:a.wrong,admitted_pairs:a.admitted_pairs,coverage:a.coverage,unit_effective_count:a.unit_effective_count,unit_local_entropy:a.unit_local_entropy,intervention:a.intervention};
}
const comparisons={};for(const arm of arms.filter(x=>x!=="nuisance"))for(const seed of seeds){
 const get=c=>sets[[arm,seed,c].join("/")];const orig=get("original"),ctr=Object.fromEntries(controls.map(c=>[c,get(c)])),nuis=sets[["nuisance",seed,"original"].join("/")];const only=orig.filter(i=>controls.every(c=>!ctr[c].includes(i))&&!nuis.includes(i));const hard=get("hard_units");const r={original:orig.length,controls:Object.fromEntries(controls.map(c=>[c,ctr[c].length])),nuisance:nuis.length,hard:hard.length,uniform:get("uniform_units").length,original_only_no_control_or_nuisance:only.length,original_only_indices:only,hard_preserved_original:orig.filter(i=>hard.includes(i)).length,paired:Object.fromEntries(controls.map(c=>[c,{original_only:orig.filter(i=>!ctr[c].includes(i)).length,control_only:ctr[c].filter(i=>!orig.includes(i)).length,both:orig.filter(i=>ctr[c].includes(i)).length}]))};comparisons[`${arm}/${seed}`]=r;
}
const both={};for(const arm of arms.filter(x=>x!=="nuisance")){const a=comparisons[`${arm}/${seeds[0]}`],b=comparisons[`${arm}/${seeds[1]}`];both[arm]={strict_both_seeds:sets[`${arm}/${seeds[0]}/original`].filter(i=>sets[`${arm}/${seeds[1]}/original`].includes(i)).length,unique_control_gap_both_seeds:a.original_only_indices.filter(i=>b.original_only_indices.includes(i)).length};}
req(JSON.stringify(dict["nuisance/621203/original"].pair_rows)===JSON.stringify(dict["nuisance/621203/zero"].pair_rows),"nuisance zero identical seed1");req(JSON.stringify(dict["nuisance/621204/original"].pair_rows)===JSON.stringify(dict["nuisance/621204/zero"].pair_rows),"nuisance zero identical seed2");
return {stage:"T62 audit after completed run",scope:"real historical LSA-T weak caption association; no new inference, no free translation, no global blind test",run:47120810833,job:144304006056,producer:"e5512feb8c7440593852ed0c38b366dedf9f5353",log_characters:raw.length,checks,reported_matrix_rows:tags.RESULT.length,score_matrix_rows:tags.RESULT.filter(x=>x.pair_rows).reduce((a,x)=>a+x.pair_rows.length,0),cohorts:p.pairs,recordings:p.recordings,support,comparisons,both,summaries,by_recording:by,decision:"No promotion; no robust semantic improvement. Original-only intersection is descriptive, not a new inferential test."};
}
console.log(JSON.stringify(audit(fs.readFileSync(process.argv[2],"utf8")),null,2));
