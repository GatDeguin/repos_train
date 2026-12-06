// Reproduce with node research/numerales/concordancia/audit_reciprocity.mjs
// Retrospective audit of existing weak subtitle labels, not linguistic validation.
import fs from 'node:fs';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
const bytes=fs.readFileSync(new URL('./resultado.json',import.meta.url));
const sha=crypto.createHash('sha1').update('blob '+bytes.length+'\0').update(bytes).digest('hex');
assert.equal(sha,'a6343b75b2a5c3667b40315a71a554acfc95cc13');
const d=JSON.parse(bytes);
function bounds(q){
  assert.equal(q.abstentions,0);
  assert.equal(q.pair_ties,0);
  const a=q.by_label['0'].correct,b=q.by_label['1'].correct,n=q.pairs,r=q.plural_above_singular;
  // x both correct; a+b-2x exactly one correct. A pair with both correct
  // always ranks correctly; a pair with both incorrect never ranks correctly.
  return Array.from({length:n+1},(_,x)=>x).filter(x=>x<=Math.min(a,b,r)&&x>=Math.max(0,a+b-n)&&r<=a+b-x);
}
function compare(p,b){
  const keys=Object.keys(p.by_recording_hash).sort();
  assert.deepEqual(keys,Object.keys(b.by_recording_hash).sort());
  const rows=keys.map(g=>{
    const [pa,n]=p.by_recording_hash[g],[ba,m]=b.by_recording_hash[g];
    assert.equal(n,m);
    return {g,pa,ba,n,delta:pa-ba,rate:(pa-ba)/n};
  });
  function signflip(key){
    const xs=rows.map(r=>r[key]),observed=xs.reduce((a,b)=>a+b,0);
    const total=2**xs.length;
    let exceed=0;
    for(let j=0;j<total;j++){
      const s=xs.reduce((acc,x,i)=>acc+x*((j>>i)&1?1:-1),0);
      if(s>=observed-1e-10)exceed++;
    }
    return {observed,exceed,total,p:exceed/total};
  }
  return {groups:rows,macro_recording_posture:rows.reduce((a,r)=>a+r.pa/r.n,0)/rows.length,
    macro_recording_comparator:rows.reduce((a,r)=>a+r.ba/r.n,0)/rows.length,
    raw:signflip('delta'),macro:signflip('rate')};
}
const p=d.models.posture,b=d.models.T116_oracle_noun;
const results={source_git_blob_sha1:sha,source_sha256:crypto.createHash('sha256').update(bytes).digest('hex'),
   reference_commit:'2bc657cb68257e1bbffeaa232c9e02c3cbf2d968',
   interpretation:'retrospective descriptive conditional group sign-flip; not independent confirmatory evidence; unknown signer identity; no new pose opened',
   comparison:compare(p.original,b.original),
   reciprocal_feasible_counts:{posture_original:bounds(p.original),posture_static:bounds(p.static),posture_shuffle:bounds(p.shuffle),posture_reverse:bounds(p.reverse),T116_original:bounds(b.original)}};
assert.deepEqual(results.reciprocal_feasible_counts.posture_original,[5,6,7]);
assert.deepEqual(results.reciprocal_feasible_counts.T116_original,[1,2]);
assert.equal(results.comparison.raw.p,0.0625);
console.log(JSON.stringify(results,null,2));
