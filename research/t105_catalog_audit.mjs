// T105 reproducible catalog metadata audit. Node >=18.
import {readFileSync} from 'node:fs';
function audit(data) {
  const a = {train:{},dev:{}};
  const seen = {train:new Set(),dev:new Set()};
  const groups={train:new Map(),dev:new Map()};
  const hashless = new Set();
  for(const r of data.rows) {
    if(!["train","dev"].includes(r.split))continue;
    const m=groups[r.split];
    if(!m.has(r.video_ref))m.set(r.video_ref,[]);
    m.get(r.video_ref).push(r);
    if(r.signer)seen[r.split].add(r.signer);
  }
  for(const sp of ["train","dev"]){
    let n=0,unknown=0,eligible=0,pairs=0,groups6=0,eligibleGroups=0,overlaps=0,adjacent=0;
    let counts=[];
    for(const [name,rr] of groups[sp]){
      n+=rr.length;unknown+=rr.filter(r=>!r.signer).length;
      const timeline=rr.slice().sort((x,y)=>Number(x.start)-Number(y.start));
      let end=-Infinity;
      for(const r of timeline){if(Number(r.start)<end)overlaps++;end=Math.max(end,Number(r.end));}
      const dur=r=>Number(r.end)-Number(r.start);
      const ar=rr.filter(r=>dur(r)>=1.5&&dur(r)<=15).sort((x,y)=>dur(x)-dur(y)||(x.id<y.id?-1:x.id>y.id?1:0));
      eligible+=ar.length;if(ar.length>=8)eligibleGroups++;
      const used=new Set();let p=0;
      for(let i=0;i<ar.length;i++){
        if(used.has(i))continue;
        for(let j=i+1;j<ar.length;j++){
          if(used.has(j))continue;
          if(dur(ar[j])>1.22*dur(ar[i]))break;
          if(!(Number(ar[i].end)+1<=Number(ar[j].start)||Number(ar[j].end)+1<=Number(ar[i].start)))continue;
          used.add(i);used.add(j);p++;break;
        }
      }
      pairs+=p;if(p>=6)groups6++;counts.push(p);
    }
    counts.sort((x,y)=>x-y);
    a[sp]={n,recordings:groups[sp].size,signer_labels:seen[sp].size,missing_signer:unknown,eligible_duration:eligible,groups_ge8_eligible:eligibleGroups,greedy_nonoverlap_duration_pairs:pairs,groups_ge6_pairs:groups6,minimum_pairs:counts[0],maximum_pairs:counts.at(-1),overlapping_intervals:overlaps};
  }
  return {revision:data.revision,splits:a,shared_video_refs:[...groups.train.keys()].filter(x=>groups.dev.has(x)).length,scope:"train/dev metadata only; no text or poses evaluated; greedy pairs before text difference filter, not exact maximum or semantic evidence"};
}
console.log(JSON.stringify(audit(JSON.parse(readFileSync(process.argv[2]||'docs/catalog/lsat.json','utf8'))),null,2));
