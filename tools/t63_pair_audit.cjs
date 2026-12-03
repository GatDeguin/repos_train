"use strict";
function audit(log, strictComplete=true) {
  const records=[];
  for(const line of log.split(/\r?\n/)){
    const m=line.match(/\b(T62_(?:PROTOCOL|SUPPORT|CAL|FROZEN|ALL_FROZEN|RESULT|COMPLETE)) (\{.*\})\s*$/);
    if(m)records.push({tag:m[1],data:JSON.parse(m[2])});
    else if(/\bT60_ACQUIRE /.test(line)){
      const p=line.match(/\bT60_ACQUIRE (\{.*\})\s*$/);
      if(p)records.push({tag:"ACQUIRE",data:JSON.parse(p[1])});
    }
  }
  let checks=0;const assert=(x,msg)=>{if(!x)throw new Error(msg);checks++};
  const items=t=>records.filter(r=>r.tag===t).map(r=>r.data);
  const eps=1e-6,thresholds=[eps,.01,.1],arms=["context","units","hist","units_raw","nuisance"],seeds=[621203,621204];
  const ordinary=["original","static","reverse","shuffle","track_shuffle","zero","empty","uniform_units","hard_units"];
  const nuisance=["original","zero","empty","uniform_units","hard_units"];
  const protocol=items("T62_PROTOCOL")[0],support=items("T62_SUPPORT")[0];
  if(strictComplete){
    assert(items("T62_COMPLETE").length===1,"missing completion marker");
    assert(items("T62_PROTOCOL").length===1&&items("T62_SUPPORT").length===1,"missing/duplicate protocol");
    assert(items("T62_ALL_FROZEN").length===1,"missing freeze marker");
    const f=records.findIndex(r=>r.tag==="T62_ALL_FROZEN");
    assert(records.findIndex(r=>r.tag==="ACQUIRE"&&r.data.stage==="holdout")>f,"holdout not acquired after freeze");
    assert(records.filter(r=>r.tag==="T62_FROZEN").length===10,"wrong checkpoint count");
    assert(records.filter(r=>r.tag==="T62_CAL").length===50,"wrong epoch count");
    const groups=Object.fromEntries(Object.entries(protocol.recording_hashes).map(([k,v])=>[k,new Set(v)]));
    for(const k of ["fit","cal","holdout"])assert(groups[k].size===protocol.recordings[k],"recording count");
    for(const [a,b] of [["fit","cal"],["fit","holdout"],["cal","holdout"]])assert(![...groups[a]].some(x=>groups[b].has(x)),"recording overlap");
    assert(protocol.historical_train_only===true&&protocol.not_global_blind===true,"scope mismatch");
    const end=items("T62_COMPLETE")[0];assert(end.official_test_opened===false&&end.promotion===false,"unexpected promotion/test");
    const frozen=items("T62_FROZEN"),cal=items("T62_CAL");
    for(const seed of seeds){
      const f=frozen.filter(r=>r.seed===seed);assert(new Set(f.map(r=>r.initial_sha256)).size===1,"unequal initializations");
      for(const arm of arms){
        const rr=cal.filter(r=>r.arm===arm&&r.seed===seed);assert(rr.length===5&&new Set(rr.map(x=>x.epoch)).size===5,"missing epochs");
        const best=rr.slice().sort((a,b)=>b.strict-a.strict||a.loss-b.loss||a.epoch-b.epoch)[0];
        assert(f.find(r=>r.arm===arm).epoch===best.epoch,"CAL checkpoint mismatch");
      }
    }
  }
  const rows=items("T62_RESULT"),table=new Map(),pairsBy=new Map();
  function reconstruct(p){
    const s=p.scores;assert(Array.isArray(s)&&s.length===2&&s.every(r=>r.length===2&&r.every(Number.isFinite)),"invalid score matrix");
    assert(typeof p.admitted==="boolean"&&typeof p.supported==="boolean"&&(!p.admitted||p.supported),"invalid support");
    const [[aa,ab],[ba,bb]]=s;
    const gap=[Math.fround(aa-ab),Math.fround(bb-ba),Math.fround(aa-ba),Math.fround(bb-ab)];
    const margin=Math.fround(Math.fround(gap[0]+gap[1])/2),min=Math.min(...gap);
    return {...p,gap,margin,min,strict:p.admitted&&min>eps,assigned:p.admitted&&margin>eps,tied:p.admitted&&Math.abs(margin)<=eps,wrong:p.admitted&&margin< -eps};
  }
  let identity=null;
  for(const r of rows){
    const k=[r.arm,r.seed,r.condition].join(":");assert(!table.has(k),"duplicate "+k);table.set(k,r);
    if(r.condition==="empty"){assert(r.strict===0&&r.assigned===0&&r.coverage===0&&r.no_forward===true&&r.abstained===2*r.pairs,"empty gate");continue}
    assert(Array.isArray(r.pair_rows)&&r.pair_rows.length===r.pairs,"missing pair rows");
    const q=r.pair_rows.map(reconstruct).sort((a,b)=>a.pair-b.pair);pairsBy.set(k,q);
    assert(q.every((p,i)=>p.pair===i),"pair index mismatch");
    const sig=JSON.stringify(q.map(p=>[p.pair,p.recording,p.supported]));if(identity===null)identity=sig;assert(identity===sig,"pair identity/support mismatch");
    for(const [name,field] of [["supported","supported"],["admitted_pairs","admitted"],["strict","strict"],["assigned","assigned"],["ties","tied"],["wrong","wrong"]]){
      assert(q.filter(p=>p[field]).length===r[name],"aggregate mismatch "+k+" "+name);
    }
    const admitted=q.filter(p=>p.admitted);
    if(admitted.length){const mean=admitted.reduce((v,p)=>v+p.margin,0)/admitted.length;assert(Math.abs(mean-r.mean_joint_margin)<1e-5+1e-6*Math.abs(mean),"margin mismatch")}
    else assert(r.mean_joint_margin===null,"missing margin null");
    assert(r.admitted+r.abstained===r.clips&&r.clips===2*r.pairs,"clip denominator");
    assert(Math.abs(r.coverage-r.admitted/r.clips)<1e-9,"coverage");
    for(const [rec,v] of Object.entries(r.by_recording)){
      const qq=q.filter(p=>p.recording===rec);assert(qq.length===v.pairs,"recording denominator");
      for(const [name,field] of [["supported","supported"],["admitted_pairs","admitted"],["strict","strict"],["assigned","assigned"],["ties","tied"]])
        assert(qq.filter(p=>p[field]).length===v[name],"recording counts");
    }
    assert(Object.values(r.by_recording).reduce((a,v)=>a+v.pairs,0)===r.pairs,"recording missing");
    if(r.intervention){
      const i=r.intervention;assert(i.feature_masks_clock_equal===true,"mask/clock control");
      assert(i.changed_observations<=i.native_observations&&i.changed_frames<=i.native_frames,"invalid intervention count");
    }
    if(r.condition==="uniform_units"&&r.arm!=="context")assert(r.mean_abs_evidence===0&&r.strict===0&&r.assigned===0,"unit uniformization gate");
  }
  if(strictComplete){
    const keys=arms.flatMap(a=>seeds.flatMap(s=>(a==="nuisance"?nuisance:ordinary).map(c=>[a,s,c].join(":"))));
    assert(keys.length===82&&table.size===82&&keys.every(k=>table.has(k)),"incomplete result lattice");
  }
  const summary=[...pairsBy].map(([key,q])=>{
    const r=table.get(key);
    return {key,pairs:r.pairs,admitted_pairs:r.admitted_pairs,coverage:r.coverage,
      strict:thresholds.map(t=>q.filter(p=>p.admitted&&p.min>t).length),
      assignment:thresholds.map(t=>q.filter(p=>p.admitted&&p.margin>t).length),
      ties:r.ties,wrong:r.wrong,unit_effective_count:r.unit_effective_count,
      unit_entropy_difference:r.unit_entropy_difference,mean_abs_evidence:r.mean_abs_evidence,
      top_k_caption_occurrence:r.top_k_caption_occurrence,
      modified_fraction:r.intervention?r.intervention.changed_frames/Math.max(1,r.intervention.native_frames):null}
  });
  function compare(a,b){
    if(!pairsBy.has(a)||!pairsBy.has(b))return null;
    const aa=pairsBy.get(a),bb=pairsBy.get(b);
    const common=aa.map((p,i)=>[p,bb[i]]).filter(([x,y])=>x.admitted&&y.admitted);
    return {a,b,common:common.length,thresholds:thresholds.map(t=>{
      let gains=0,losses=0,both=0,neither=0;const per={};
      for(const [x,y] of common){
        const xa=x.min>t,ya=y.min>t;
        if(xa&&ya)both++;else if(xa)gains++;else if(ya)losses++;else neither++;
        const g=per[x.recording]??={n:0,gains:0,losses:0};
        g.n++;g.gains+=Number(xa&&!ya);g.losses+=Number(!xa&&ya);
      }
      return {t,gains,losses,both,neither,net:gains-losses,recordings:per};
    })};
  }
  const comparisons=[];
  for(const seed of seeds){
    const k=`units:${seed}:original`;
    for(const a of ["context","hist","units_raw","nuisance"])comparisons.push(compare(k,`${a}:${seed}:original`));
    for(const c of ordinary.filter(c=>!["original","empty"].includes(c)))comparisons.push(compare(k,`units:${seed}:${c}`));
  }
  return {checks,thresholds,scope:"Descriptive historical TRAIN holdout. Pair scores from producer; no independent re-inference; higher thresholds diagnostic, not a promotion rule.",protocol,support,summary,comparisons:comparisons.filter(Boolean)};
}
function selftest(){
  const eps=1e-6;
  function make(scores){
    const p={pair:0,recording:"a",supported:true,admitted:true,scores};
    const [[a,b],[c,d]]=scores,g=[Math.fround(a-b),Math.fround(d-c),Math.fround(a-c),Math.fround(d-b)];
    const joint=Math.fround(Math.fround(g[0]+g[1])/2),strict=Number(g.every(x=>x>eps)),assigned=Number(joint>eps),ties=Number(Math.abs(joint)<=eps),wrong=Number(joint< -eps);
    return {arm:"units",seed:621203,condition:"original",pairs:1,supported:1,admitted_pairs:1,strict,assigned,ties,wrong,mean_joint_margin:joint,clips:2,admitted:2,abstained:0,coverage:1,by_recording:{a:{pairs:1,supported:1,admitted_pairs:1,strict,assigned,ties}},pair_rows:[p],mean_abs_evidence:1};
  }
  const cases=[
    [make([[1,0],[0,1]]),[1,1,1],[1,1,1]],
    [make([[10,0],[9,1]]),[0,0,0],[1,1,1]],
    [make([[1e-5,0],[0,1e-5]]),[1,0,0],[1,0,0]],
    [make([[5,3],[5,3]]),[0,0,0],[0,0,0]]
  ];
  let checks=0;
  for(const [row,strict,assigned] of cases){
    const q=audit("T62_RESULT "+JSON.stringify(row),false);if(JSON.stringify(q.summary[0].strict)!==JSON.stringify(strict)||JSON.stringify(q.summary[0].assignment)!==JSON.stringify(assigned))throw Error("fixture failed");checks+=q.checks+2;
  }
  const bad=make([[1,0],[0,1]]);bad.strict=0;let failed=false;
  try{audit("T62_RESULT "+JSON.stringify(bad),false)}catch(e){failed=true}
  if(!failed)throw Error("corrupt aggregate accepted");
  return {fixture_cases:cases.length,checks:checks+1,corrupted_aggregate_rejected:failed};
}
if(require.main===module){const fs=require("node:fs");if(process.argv[2]==="--selftest"){console.log(JSON.stringify(selftest(),null,2));}else{const s=fs.readFileSync(process.argv[2],"utf8");console.log(JSON.stringify(audit(s),null,2));}}
module.exports={audit,selftest};
