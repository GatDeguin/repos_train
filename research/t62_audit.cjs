// Recount T62 from the downloaded GitHub job text log; node t62_audit.cjs job.log
function audit(log){
  const lines=log.split("\n");
  const es=lines.flatMap((l,i)=>{const m=l.match(/\b(T62_(?:PROTOCOL|SUPPORT|CAL|FROZEN|ALL_FROZEN|RESULT|COMPLETE)|T60_RECEIPTS)\s+(\{.*\})/);return m?[{line:i,tag:m[1],...JSON.parse(m[2])}]:[]});
  let checks=0;const assert=(ok,msg)=>{checks++;if(!ok)throw Error(msg)};
  const bytag=t=>es.filter(x=>x.tag===t);
  const proto=bytag("T62_PROTOCOL")[0], support=bytag("T62_SUPPORT")[0], freeze=bytag("T62_FROZEN"), result=bytag("T62_RESULT"), cal=bytag("T62_CAL"), receipts=bytag("T60_RECEIPTS");
  assert(freeze.length===10&&cal.length===50&&result.length===82,"incomplete");
  assert(bytag("T62_COMPLETE").length===1,"completion");
  const sets=Object.fromEntries(Object.entries(proto.recording_hashes).map(([k,v])=>[k,new Set(v)]));
  for(const [k,s] of Object.entries(sets))assert(s.size===proto.recordings[k],"recording count");
  assert(![...sets.fit].some(x=>sets.cal.has(x)||sets.holdout.has(x))&&! [...sets.cal].some(x=>sets.holdout.has(x)),"recording separation");
  assert(receipts.length===3,"receipts");
  for(const r of receipts)assert(r.clips===2*proto.pairs[r.stage],"clip count");
  assert(freeze.every(x=>x.line<bytag("T62_ALL_FROZEN")[0].line)&&bytag("T62_ALL_FROZEN")[0].line<receipts.find(x=>x.stage==="holdout").line,"freeze ordering");
  for(const f of freeze){
    const c=cal.filter(x=>x.arm===f.arm&&x.seed===f.seed).sort((a,b)=>b.strict-a.strict||a.loss-b.loss||a.epoch-b.epoch);
    assert(c.length===5&&c[0].epoch===f.epoch,"cal selection");
  }
  const ix=new Map();
  const eps=1e-6;
  const sum=a=>a.reduce((s,x)=>s+x,0);
  const rowstat=r=>{const [[a,b],[c,d]]=r.scores;const g=[Math.fround(a-b),Math.fround(d-c),Math.fround(a-c),Math.fround(d-b)];const j=Math.fround(Math.fround(g[0]+g[1])/2);return {...r,margin:j,min:Math.min(...g),strict:r.admitted&&g.every(x=>x>eps),assigned:r.admitted&&j>eps,tied:r.admitted&&Math.abs(j)<=eps,wrong:r.admitted&&j< -eps}};
  let ref;
  for(const x of result){
    if(x.condition==="empty"){assert(x.strict===0&&x.coverage===0&&x.abstained===72,"empty");continue;}
    assert(x.pair_rows.length===36,"pair count");const rr=x.pair_rows.map(rowstat);
    const ident=rr.map(r=>[r.pair,r.recording,r.supported,r.admitted]);
    if(!ref)ref=JSON.stringify(ident);else assert(JSON.stringify(ident)===ref,"support/identity mismatch");
    for(const k of ["strict","assigned","wrong"])assert(sum(rr.map(r=>+r[k]))===x[k],k+" recount");
    assert(sum(rr.map(r=>+r.tied))===x.ties,"tie recount");
    assert(sum(rr.map(r=>+r.admitted))===x.admitted_pairs,"admission");
    assert(sum(rr.map(r=>+r.supported))===x.supported,"support");
    const admitted=rr.filter(r=>r.admitted);
    assert(Math.abs(sum(admitted.map(r=>r.margin))/admitted.length-x.mean_joint_margin)<1e-6,"margin");
    for(const [record,b] of Object.entries(x.by_recording)){const sub=rr.filter(r=>r.recording===record);assert(sub.length===b.pairs,"group count");for(const k of ["strict","assigned"])assert(sum(sub.map(r=>+r[k]))===b[k],"group "+k);}
    if(x.intervention)assert(x.intervention.feature_masks_clock_equal===true,"mask equality");
    ix.set([x.arm,x.seed,x.condition].join("/"),rr);
  }
  const get=(a,s,c)=>ix.get([a,s,c].join("/"));
  const controls=["static","reverse","shuffle","track_shuffle","zero"];
  const comparisons=[], consensus=[];
  for(const arm of proto.arms){
    for(const seed of proto.seeds){
      const original=get(arm,seed,"original");
      const negatives=arm==="nuisance"?["zero"]:controls;
      const cs=negatives.map(condition=>{const v=get(arm,seed,condition);const common=original.filter(r=>r.admitted);return {condition,original_only:common.filter(r=>r.strict&&!v[r.pair].strict).length,control_only:common.filter(r=>!r.strict&&v[r.pair].strict).length,both:common.filter(r=>r.strict&&v[r.pair].strict).length,margin_original_gt:common.filter(r=>r.margin>v[r.pair].margin+eps).length,mean_joint_delta:sum(common.map(r=>r.margin-v[r.pair].margin))/common.length};});
      const nuisance=get("nuisance",seed,"original");
      const hard=get(arm,seed,"hard_units");
      const strict=original.filter(r=>r.strict);
      comparisons.push({arm,seed,strict:strict.length,admitted:original.filter(r=>r.admitted).length,controls:cs,
        strict_above_1e3:strict.filter(r=>r.min>.001).length,strict_above_1e2:strict.filter(r=>r.min>.01).length,
        original_strict_all_controls_not:strict.filter(r=>negatives.every(c=>!get(arm,seed,c)[r.pair].strict)).length,
        original_strict_all_controls_and_nuisance_not:strict.filter(r=>negatives.every(c=>!get(arm,seed,c)[r.pair].strict)&&!nuisance[r.pair].strict).length,
        hard_same_pair:strict.filter(r=>hard[r.pair].strict).length,
        hard_strict:hard.filter(r=>r.strict).length});
    }
    const [s1,s2]=proto.seeds;const a=get(arm,s1,"original"),b=get(arm,s2,"original");
    const both=a.filter(r=>r.strict&&b[r.pair].strict);
    consensus.push({arm,strict_both_seeds:both.length,strict_both_and_no_negative_either_seed:both.filter(r=>proto.seeds.every(s=>(arm==="nuisance"?["zero"]:controls).every(c=>!get(arm,s,c)[r.pair].strict)&&!get("nuisance",s,"original")[r.pair].strict)).length,recordings_with_both:new Set(both.map(r=>r.recording)).size});
  }
  return {source_job:144304006056,source_commit:"e5512feb8c7440593852ed0c38b366dedf9f5353",checks,protocol:{pairs:proto.pairs,recordings:proto.recordings,plan_sha256:proto.plan_sha256,supported_pairs:support.supported_pairs},receipts:receipts.map(({stage,clips,native_frames,receipt_sha256})=>({stage,clips,native_frames,receipt_sha256})),frozen:freeze.map(({arm,seed,epoch,weights_sha256})=>({arm,seed,epoch,weights_sha256})),comparisons,consensus,limitations:"Exploratory post-hoc diagnostics, no promotion; thresholds 0.001 and 0.01 descriptive, not calibrated. Same historical TRAIN holdout, not independent confirmatory test."}
}
const fs=require('node:fs');console.log(JSON.stringify(audit(fs.readFileSync(process.argv[2],'utf8')),null,2));
