// node audit_t71_kinematic.cjs t68b.log t70.log > audit.json
const fs=require("node:fs");
function audit(logs,params){
 let checks=0;const req=(x,w)=>{if(!x)throw Error(w);checks++};
 const tags=logs.map(raw=>{const t={},lines={};for(const [i,l] of raw.split("\n").entries()){const m=l.match(/(T(?:68|70)_[A-Z_]+) (\{.*\})\s*$/);if(m){(t[m[1]]??=[]).push(JSON.parse(m[2]));(lines[m[1]]??=[]).push(i);}}return {t,lines};});
 const [a,b]=tags.map(z=>z.t);
 req(a.T68_B_COMPLETE[0].models===6&&a.T68_B_COMPLETE[0].caption_heads===0&&!a.T68_B_COMPLETE[0].official_test_opened,"T68 completion");
 req(b.T70_COMPLETE[0].models===6&&!b.T70_COMPLETE[0].official_test_opened&&!b.T70_COMPLETE[0].promotion,"T70 completion");
 req(a.T68_GEOMETRY_PROTOCOL[0].plan_sha256===b.T70_PROTOCOL[0].plan_sha256,"same plan");
 req(b.T70_VERIFIED_RECEIPT.length===2&&b.T70_VERIFIED_RECEIPT.every(x=>x.matches_T68B),"source receipts");
 req(a.T68_B_RESULT.length===30&&a.T68_B_BASELINE.length===2&&b.T70_RESULT.length===33,"complete counts");
 for(const k of ["clips","recordings","sampled_frames","short_clips","windows","targets_by_horizon"])req(JSON.stringify(a.T68_B_FIT_BANK[0][k])===JSON.stringify(b.T70_FIT_BANK[0][k]),"FIT "+k);
 for(const k of ["clips","recordings","sampled_frames","short_clips","windows","targets_by_horizon","admitted_pairs"])req(JSON.stringify(a.T68_B_HOLDOUT_BANK[0][k])===JSON.stringify(b.T70_HOLDOUT_BANK[0][k]),"holdout "+k);
 req(tags[0].lines.T68_B_ALL_FROZEN[0]<tags[0].lines.T68_B_HOLDOUT_BANK[0]&&tags[1].lines.T70_ALL_FROZEN[0]<tags[1].lines.T70_HOLDOUT_BANK[0],"freeze order");
 const support=a.T68_B_HOLDOUT_BANK[0].targets_by_horizon,expectedRows=a.T68_B_HOLDOUT_BANK[0].paired_windows, expectedAd=a.T68_B_HOLDOUT_BANK[0].admitted_pairs;
 const metrics={},sets={},matrices={};let nMatrices=0,common=null;
 for(const [stage,results] of [["T68B",[...a.T68_B_BASELINE.map(z=>({...z,condition:"original",seed:null})),...a.T68_B_RESULT]],["T70",b.T70_RESULT]])for(const r of results){
  const key=[stage,r.arm,r.seed??"fixed",r.condition].join("/");req(!(key in metrics),"duplicate");
  const f=r.forecast,by=r.forecast_by_recording;
  req(f.denominator.length===4&&JSON.stringify(f.denominator)===JSON.stringify(support),"target count");
  for(let h=0;h<4;h++){req(Math.abs(f.mae[h]-f.absolute_error_sum[h]/f.denominator[h])<1e-12,"MAE");
   req(Object.values(by).reduce((s,x)=>s+x.denominator[h],0)===f.denominator[h],"group denom");
   req(Math.abs(Object.values(by).reduce((s,x)=>s+x.absolute_error_sum[h],0)-f.absolute_error_sum[h])<1e-6,"group error");
   for(const q of Object.values(by))req(Math.abs(q.mae[h]-q.absolute_error_sum[h]/q.denominator[h])<1e-12,"group MAE");}
  const p=r.reciprocal_prediction;req(p.pairs===expectedRows&&p.pair_rows.length===expectedRows,"pair count");
  const sup=p.pair_rows.map(x=>[x.pair,x.recording,x.admitted,x.coordinates]);if(common===null)common=JSON.stringify(sup);req(JSON.stringify(sup)===common,"identical support");
  const strict=[],assigned=[],ties=[],wrong=[],ad=[],byRec={};let marginSum=0,interactionSum=0,rowBias=0,colBias=0;
  for(let i=0;i<p.pair_rows.length;i++){const x=p.pair_rows[i];req(x.pair===i,"order");const z=byRec[x.recording]??={pairs:0,admitted:0,strict:0,assigned:0,ties:0,wrong:0};z.pairs++;
   if(!x.admitted){req(!x.costs,"abstained no costs");continue}
   req(x.coordinates>=20&&x.costs.flat().every(y=>Number.isFinite(y)&&y>=0),"valid costs");
   const [[aa,ab],[ba,bb]]=x.costs,g=[ab-aa,ba-bb,ba-aa,ab-bb],m=(g[0]+g[1])/2;
   const I=(ab+ba-aa-bb)/4,R=(aa+ab-ba-bb)/4,C=(aa+ba-ab-bb)/4;
   req(Math.abs(Math.min(...g)-2*(I-Math.max(Math.abs(R),Math.abs(C))))<1e-12,"strict identity");
   const st=g.every(t=>t>1e-6),w=m>1e-6,t=Math.abs(m)<=1e-6,ww=m< -1e-6;
   ad.push(i);if(st)strict.push(i);if(w)assigned.push(i);if(t)ties.push(i);if(ww)wrong.push(i);
   z.admitted++;z.strict+=Number(st);z.assigned+=Number(w);z.ties+=Number(t);z.wrong+=Number(ww);
   marginSum+=m;interactionSum+=I;rowBias+=Math.abs(R);colBias+=Math.abs(C);nMatrices++;
  }
  req(ad.length===expectedAd&&assigned.length+ties.length+wrong.length===ad.length,"admission partition");
  for(const [k,v] of Object.entries({admitted:ad.length,strict:strict.length,assigned:assigned.length,ties:ties.length,wrong:wrong.length}))req(p[k]===v,key+" "+k);
  for(const [k,v] of Object.entries(byRec))for(const [f,n] of Object.entries(v))req(p.by_recording[k][f]===n,"recording "+key);
  if(r.condition==="zero"&&r.arm!=="nuisance"){req(JSON.stringify(f.mae)===JSON.stringify(a.T68_B_BASELINE[0].forecast.mae),"zero= persistence");req(ties.length===ad.length&&!strict.length,"zero ties");}
  sets[key]={strict,assigned,ties,wrong};matrices[key]=p.pair_rows;
  metrics[key]={mae:f.mae,absolute_error_sum:f.absolute_error_sum,denominator:f.denominator,forecast_by_recording:by,strict:strict.length,assigned:assigned.length,ties:ties.length,wrong:wrong.length,admitted:ad.length,by_recording:byRec,mean_margin:marginSum/ad.length,mean_interaction:interactionSum/ad.length,mean_abs_row_bias:rowBias/ad.length,mean_abs_column_bias:colBias/ad.length};
 }
 const compare=(x,y)=>{const A=metrics[x],B=metrics[y],s=sets[x],t=sets[y];const totalA=A.absolute_error_sum.reduce((a,b)=>a+b,0),totalB=B.absolute_error_sum.reduce((a,b)=>a+b,0);const delta=A.mae.map((v,i)=>(B.mae[i]-v)/B.mae[i]);const rec={};for(const k of Object.keys(A.forecast_by_recording))rec[k]=A.forecast_by_recording[k].mae.map((v,i)=>B.forecast_by_recording[k].mae[i]-v);const pair=(a,b)=>({new_only:a.filter(i=>!b.includes(i)).length,reference_only:b.filter(i=>!a.includes(i)).length,both:a.filter(i=>b.includes(i)).length});return {relative_improvement_by_horizon:delta,relative_improvement_all_coordinates:(totalB-totalA)/totalB,recording_horizon_absolute_gain:rec,recording_horizon_positive:Object.values(rec).flat().filter(x=>x>0).length,recording_horizon_total:Object.values(rec).flat().length,strict:pair(s.strict,t.strict),assigned:pair(s.assigned,t.assigned)}};
 const comparisons={};for(const seed of [681203,681204]){
  for(const ref of ["ordered","multilag","persistence"])comparisons["hybrid/"+seed+"/vs_"+ref]=compare("T70/hybrid/"+seed+"/original","T70/"+ref+"/"+(ref==="ordered"?seed:"fixed")+"/original");
  comparisons["T68B/ordered/"+seed+"/vs_persistence"]=compare("T68B/ordered/"+seed+"/original","T68B/persistence/fixed/original");
  for(const arm of ["ordered","hybrid"]){const key="T70/"+arm+"/"+seed,orig=sets[key+"/original"].strict,control=new Set(["static","reverse","shuffle","zero"].flatMap(c=>sets[key+"/"+c].strict));comparisons[key+"/exclusive"]={strict:orig.length,exclusive:orig.filter(i=>!control.has(i)).length,indices:orig.filter(i=>!control.has(i))};}
 }
 const commonHybrid=comparisons["T70/hybrid/681203/exclusive"].indices.filter(i=>comparisons["T70/hybrid/681204/exclusive"].indices.includes(i));
 return {stage:"T71 paired audit of T68B and T70 actual geometry experiments",sources:params,checks,admitted_matrices:nMatrices,all_pair_rows:Object.keys(matrices).length*expectedRows,windows:b.T70_HOLDOUT_BANK[0].windows,horizons_frames:[1,2,4,8],nominal_hz:16,metrics,comparisons,hybrid_exclusive_both_seeds:commonHybrid.length,scope:"historical geometry only, no semantics; reanalysis of producer costs and aggregates, not fresh inference"};
}
const params=[{"stage":"T68B","job":144392392881,"run":47145529905,"producer":"b1372dca6130d43fbd900f44255519c9d3e4d1f2"},{"stage":"T70","job":144411696939,"run":47150884944,"producer":"c3465f961757e5e1b11353b0ca6d4250c5be5030"}];
console.log(JSON.stringify(audit(process.argv.slice(2).map(p=>fs.readFileSync(p,"utf8")),params),null,2));
