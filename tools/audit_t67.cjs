// node audit_t67.cjs producer.log > audit.json
const fs=require("node:fs");
function audit(raw){
 const tags={};for(const l of raw.split("\n")){const m=l.match(/(T67_[A-Z_]+|T60_RECEIPTS) (\{.*\})\s*$/);if(m)(tags[m[1]]??=[]).push(JSON.parse(m[2]));}
 let checks=0;const req=(x,w)=>{if(!x)throw Error(w);checks++};
 const p=tags.T67_PROTOCOL[0],sup=tags.T67_TEXT_SUPPORT[0],f=tags.T67_ALL_FROZEN[0],c=tags.T67_COMPLETE[0];
 req(f.models===12&&!f.holdout_geometry_opened&&!f.official_test_opened,"freeze");req(c.models===12&&!c.official_test_opened&&!c.promotion&&!c.weights_or_corpus_export,"completion");
 req(tags.T67_CAL.length===48&&tags.T67_FROZEN.length===12&&tags.T67_RESULT.length===96&&tags.T67_EMPTY.length===12,"counts");
 for(const a of ["fit","cal","holdout"]){req(new Set(p.recordings[a]).size===p.recordings[a].length,"unique groups");for(const b of ["fit","cal","holdout"].filter(x=>x!==a))req(!p.recordings[a].some(x=>p.recordings[b].includes(x)),"group disjoint");req(tags.T60_RECEIPTS.find(x=>x.stage===a).clips===2*p.pairs[a],"receipt denominator")}
 for(const seed of p.seeds)for(const arm of p.arms){const h=tags.T67_CAL.filter(x=>x.seed===seed&&x.arm===arm);req(h.length===4&&h.map(x=>x.alpha).join()===p.alphas.join(),"CAL grid");const best=[...h].sort((a,b)=>b.strict-a.strict||a.mse-b.mse||a.alpha-b.alpha)[0];const z=tags.T67_FROZEN.find(x=>x.seed===seed&&x.arm===arm);req(z.alpha===best.alpha,"CAL selection")}
 const support=tags.T67_BANK;req(JSON.stringify(support[0].fit)===JSON.stringify(support[1].fit)&&JSON.stringify(support[0].cal)===JSON.stringify(support[1].cal),"shared acquisition support");
 const mat={},sets={},met={},comparisons={},parity={};let rows=0;
 for(const z of tags.T67_RESULT){const key=[z.arm,z.seed,z.condition].join("/");req(!(key in met),"duplicate");req(z.pairs===24&&z.pair_rows.length===24,"pair count");rows+=24;let st=[],win=[],tie=[],wrong=[],ad=[],safe=[],nSup=0;const by={};for(let i=0;i<24;i++){
  const q=z.pair_rows[i];req(q.pair===i,"pair id");req(!q.admitted||q.supported,"support");req(!q.geometry_safe||q.admitted,"safe");const [[a,b],[c,d]]=q.scores;req([a,b,c,d].every(Number.isFinite),"finite");const g=[a-b,d-c,a-c,d-b],m=(a+d-b-c)/2;
  const good=q.admitted&&Math.min(...g)>1e-6,w=q.admitted&&m>1e-6,t=q.admitted&&Math.abs(m)<=1e-6,l=q.admitted&&m< -1e-6;
  if(good)st.push(i);if(w)win.push(i);if(t)tie.push(i);if(l)wrong.push(i);if(q.admitted)ad.push(i);if(q.geometry_safe)safe.push(i);nSup+=Number(q.supported);
  const rr=by[q.recording]??={pairs:0,admitted:0,strict:0,assigned:0,ties:0};rr.pairs++;rr.admitted+=Number(q.admitted);rr.strict+=Number(good);rr.assigned+=Number(w);rr.ties+=Number(t);
 }
 for(const [k,v] of Object.entries({supported:nSup,admitted_pairs:ad.length,strict:st.length,assigned:win.length,ties:tie.length,wrong:wrong.length,geometry_safe_pairs:safe.length,geometry_safe_strict:st.filter(i=>safe.includes(i)).length}))req(z[k]===v,key+"/"+k);
 req(win.length+tie.length+wrong.length===ad.length,"partition");req(z.supported===sup.supported.holdout,"text support");
 if(z.condition!=="independent_original"&&z.arm==="nuisance"){req(tie.length===ad.length&&st.length===0,"matched nuisance ties");req(z.pair_rows.every(q=>q.scores[0].every((x,i)=>x===q.scores[1][i])),"identical rows")}
 if(z.condition==="zero"&&z.arm!=="nuisance"){req(z.pair_rows.every(q=>q.scores.flat().every(x=>x===0)),"zero geometry exact");req(safe.length===0,"zero safe")}
 if(z.condition==="static"&&z.arm==="odd_only")req(z.pair_rows.every(q=>q.scores.flat().every(x=>x===0)),"static odd zero");
 mat[key]=z.pair_rows;sets[key]={st,win,ad};met[key]={strict:st.length,assigned:win.length,ties:tie.length,wrong:wrong.length,admitted:ad.length,safe:safe.length,by_recording:by,intervention:z.intervention};
 }
 for(const z of tags.T67_EMPTY)req(z.abstained===48&&z.emitted===0&&z.strict===0&&z.no_forward,"empty");
 for(const seed of p.seeds){
  const orig=mat["odd_only/"+seed+"/original"],rev=mat["odd_only/"+seed+"/global_reverse"];let max=0;for(let i=0;i<24;i++)for(let j=0;j<2;j++)for(let k=0;k<2;k++)max=Math.max(max,Math.abs(orig[i].scores[j][k]+rev[i].scores[j][k]));parity[seed]=max;
  for(const arm of p.arms){const key=arm+"/"+seed,base=sets[key+"/original"],controls=["global_reverse","reverse","shuffle","track_shuffle","static","zero"];const ex=base.st.filter(i=>controls.every(x=>!sets[key+"/"+x].st.includes(i)));
   const cmp={};for(const ctrl of controls){const z=sets[key+"/"+ctrl];cmp[ctrl]={strict:z.st.length,assigned:z.win.length,strict_original_only:base.st.filter(i=>!z.st.includes(i)).length,strict_control_only:z.st.filter(i=>!base.st.includes(i)).length};}
   comparisons[key]={original_strict:base.st.length,original_assigned:base.win.length,exclusive:ex.length,exclusive_indices:ex,controls:cmp};
  }
 }
 const shared={};for(const arm of p.arms){const a=comparisons[arm+"/"+p.seeds[0]],b=comparisons[arm+"/"+p.seeds[1]];shared[arm]={exclusive_both:a.exclusive_indices.filter(i=>b.exclusive_indices.includes(i)).length,strict_both:sets[arm+"/"+p.seeds[0]+"/original"].st.filter(i=>sets[arm+"/"+p.seeds[1]+"/original"].st.includes(i)).length}}
 const base1=tags.T67_FROZEN.find(x=>x.arm==="base"&&x.seed===p.seeds[0]),base2=tags.T67_FROZEN.find(x=>x.arm==="base"&&x.seed===p.seeds[1]);
 req(base1.model_sha256===base2.model_sha256,"base identical");req(JSON.stringify(mat["base/"+p.seeds[0]+"/original"])===JSON.stringify(mat["base/"+p.seeds[1]+"/original"]),"base identical output");
 return {stage:"T67 natural postrun audit",producer:"218c46ad9e1a6329231f37f5429fb3db09f3662f",run:47141338984,job:144377367983,checks,matrices:rows,protocol:p,source_receipts:tags.T60_RECEIPTS,support,selection:tags.T67_FROZEN,metrics:met,comparisons,shared,odd_global_reversal_score_max_error:parity,base_identical_across_seeds:true,decision:"No promotion. Signed augmentation does not outperform base on historical matched LSA-T. Pair-dependent support is a diagnostic and can remove evidence. No free translation, independent signer or global blind claim."}
}
console.log(JSON.stringify(audit(fs.readFileSync(process.argv[2],"utf8")),null,2));
