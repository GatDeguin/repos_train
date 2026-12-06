// Replay audit on T123 job log: node research/t123_audit_replay.mjs job.log
import fs from 'node:fs';
import assert from 'node:assert/strict';
const records=fs.readFileSync(process.argv[2],'utf8').split('\n').flatMap(l=>{try{return [JSON.parse(l.split(' T123 ')[1])]}catch{return []}});
const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
const by=Object.fromEntries(records.filter(x=>x.stage==='clip_ranking'&&x.mode==='original').map(x=>[x.kind,x]));
function compare(k,c){
 const A=by[k],B=by[c],ids=Object.keys(A.groups);
 const d=ids.map(g=>A.groups[g].ap-B.groups[g].ap);
 const ds=A.sample_ap.filter(x=>x.target).map(x=>{const y=B.sample_ap.find(y=>y.id===x.id);assert(y&&y.target&&x.group===y.group);return x.ap-y.ap});
 assert.equal(ds.length,96);assert.equal(d.length,8);
 const obs=mean(d);let upper=0,lower=0;
 for(let b=0;b<2**d.length;b++){const v=mean(d.map((x,i)=>b&(1<<i)?x:-x));if(v>=obs-1e-12)upper++;if(v<=obs+1e-12)lower++;}
 return {candidate:k,comparator:c,n:ds.length,groups:d.length,delta_macro:obs,delta_micro:mean(ds),group_deltas:d,group_wins:d.filter(x=>x>1e-12).length,group_losses:d.filter(x=>x< -1e-12).length,clip_wins:ds.filter(x=>x>1e-12).length,clip_losses:ds.filter(x=>x< -1e-12).length,clip_ties:ds.filter(x=>Math.abs(x)<=1e-12).length,leave_one_group_out:d.map((_,i)=>mean(d.filter((_,j)=>j!==i))),sign_flip_upper:upper/2**d.length,sign_flip_lower:lower/2**d.length};
}
const specs=[['visibility_transfer','scratch'],['visibility_transfer','permuted_transfer'],['visibility_transfer','mask_only'],['visibility_transfer','text_prior'],['native_scratch','text_prior'],['native_scratch','mask_only']];
const fixture=[[[3,1],[4,3],true,false],[[3,1],[1,3],true,true],[[3,3],[1,3],true,false],[[1,3],[3,1],false,false]].map(([a,b,expectedMargin,expectedReciprocal])=>{const da=a[0]-a[1],db=b[0]-b[1],margin=da-db,reciprocal=da>0&&db<0;assert.equal(margin>0,expectedMargin);assert.equal(reciprocal,expectedReciprocal);return {a,b,margin,reciprocal}});
console.log(JSON.stringify({comparisons:specs.map(([a,b])=>compare(a,b)),fixture},null,2));
