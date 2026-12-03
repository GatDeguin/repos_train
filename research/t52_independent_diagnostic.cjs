// No network, dependencies, corpus or weights. Node >=18.
function audit(state) {
  const models=Object.fromEntries(Object.entries(state.models).map(([k,m])=>[k,m.original_by_recording]));
  for(const [k,m] of Object.entries(state.baselines)) models[k]=m.by_recording;
  const comparison=[];
  for(const seed of [511203,511204]) for(const mode of ["raw","relation"]) for(const baseline of [`${seed}_nuisance`,"t42_visual"]){
    const candidate=`${seed}_${mode}`, a=models[candidate], b=models[baseline];
    const keys=Object.keys(a).sort(); if(keys.length!==6||keys.join()!==Object.keys(b).sort().join())throw Error("recording mismatch");
    const rows=keys.map((k,i)=>{const x=a[k],y=b[k];if(x.clips!==y.clips||x.ref_words!==y.ref_words)throw Error("denominator mismatch");return {recording_index:i+1,clips:x.clips,words:x.ref_words,candidate_edits:x.word_edits,baseline_edits:y.word_edits,delta:x.word_edits-y.word_edits}});
    const sum=(r,k)=>r.reduce((s,x)=>s+x[k],0);
    const words=sum(rows,"words"), delta=sum(rows,"delta");
    if(words!==2049||sum(rows,"clips")!==144)throw Error("incorrect CAL denominator");
    const orig=state.models[candidate].conditions.original;
    const base=state.models[baseline]?.conditions.original??state.baselines[baseline].summary;
    if(sum(rows,"candidate_edits")!==orig.word_edits||sum(rows,"baseline_edits")!==base.word_edits)throw Error("edit sum mismatch");
    const loo=rows.map(r=>(delta-r.delta)/(words-r.words));
    comparison.push({candidate,baseline,delta_edits:delta,delta_wer_pp:100*delta/words,macro_delta_pp:100*rows.reduce((s,r)=>s+r.delta/r.words,0)/rows.length,recordings_improved:rows.filter(r=>r.delta<0).length,recordings_worse:rows.filter(r=>r.delta>0).length,recordings_tied:rows.filter(r=>r.delta===0).length,loo_min_pp:100*Math.min(...loo),loo_max_pp:100*Math.max(...loo),rows});
  }
  return {scope:"historical CAL, six recordings, descriptive sensitivity, not independent signers or new test",comparisons:comparison};
}
function interaction(a,b,c,d,tol=1e-6) {
  if(![a,b,c,d,tol].every(Number.isFinite)||tol<0)throw Error("bad score");
  const forward=b-a, backward=c-d, cross=(forward+backward)/2;
  const classify=x=>x>tol?"win":x< -tol?"loss":"tie";
  return {forward,backward,cross,outcome:classify(cross),both_correct:forward>tol&&backward>tol};
}
function selftest(){
  let n=0;for(let a=0;a<=5;a++)for(let b=0;b<=5;b++)for(let c=0;c<=5;c++)for(let d=0;d<=5;d++){
    const v=interaction(a,b,c,d);
    for(const [p,q,r,s] of [[1,2,3,4],[4,0,2,5]]){
      // additive target and source offsets, NLL(y_i,x_j)=base+u_i+v_j.
      if(interaction(a+p+r,b+p+s,c+q+r,d+q+s).cross!==v.cross)throw Error("additive invariance");
      n++;
    }
    if(interaction(d,c,b,a).cross!==v.cross)throw Error("joint swap");
    if(interaction(b,a,d,c).cross!==-v.cross)throw Error("source swap");
    n+=2;
  }
  const sourceOnly=interaction(1,3,2,4),grounded=interaction(1,3,4,2),nuisance=interaction(2,2,5,5);
  if(sourceOnly.forward<=0||sourceOnly.cross!==0||grounded.cross!==2||!grounded.both_correct||nuisance.outcome!=="tie")throw Error("fixture");
  return {checks:n+3,sourceOnly,grounded,nuisance};
}
module.exports={audit,interaction,selftest};
if(require.main===module){const fs=require("node:fs");const p=process.argv[2];console.log(JSON.stringify({actual_T51:audit(JSON.parse(fs.readFileSync(p,"utf8"))),synthetic_only:selftest()},null,2));}
