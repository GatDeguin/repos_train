// T124 metadata-only audit. No media, weights or reserved bank.
// node research/t124_polarity_admission.mjs fuentes_polaridad.json neg_resultado.json signs_database.json diccionario.json
import fs from 'node:fs';
function audit(m,p,h,c){
 const y=p.rows.map(r=>r[3]), n=y.length;
 const assert=(v,msg)=>{if(!v)throw Error(msg)};
 assert(n===4&&JSON.stringify(y)==="[0,1,0,1]","unexpected pilot");
 function metrics(pred){let hits=pred.map((x,i)=>x===y[i]);return {n,top1:hits.filter(Boolean).length,reciprocal_pairs:Number(hits[0]&&hits[1])+Number(hits[2]&&hits[3]),coverage:pred.filter(x=>x!==null).length/n,macro_f1:[0,1].map(k=>2*pred.filter((v,i)=>v===k&&y[i]===k).length/(pred.filter(v=>v===k).length+y.filter(v=>v===k).length)).reduce((a,b)=>a+b)/2,predictions:pred};}
 const rank=(a)=>{a=a.map(r=>r.slice());let k=0;for(let j=0;j<a[0].length&&k<a.length;j++){let i=a.findIndex((r,i)=>i>=k&&Math.abs(r[j])>1e-9);if(i<0)continue;[a[k],a[i]]=[a[i],a[k]];let d=a[k][j];a[k]=a[k].map(v=>v/d);for(i=0;i<a.length;i++)if(i!==k){d=a[i][j];a[i]=a[i].map((v,l)=>v-d*a[k][l]);}k++;}return k;};
 const d=p.rows.map(([s,_,v])=>[1,Number(s==="HandUp"),Number(v==="gustar")]);
 const add=d.map(r=>r.slice()), interaction=d.map(r=>[...r,r[1]*r[2]]);
 const withY=a=>a.map((r,i)=>[...r,y[i]]);
 const oracle=d.map(r=>r[1]^r[2]);assert(oracle.every((v,i)=>v===y[i]),"alias differs");
 const train=m.Cuaderno.map((q,i)=>({v:["haber","entender","gustar"][Math.floor(i/2)],y:i%2,bytes:q.bytes}));
 const dev=p.rows.map(([s,i,v,k])=>({v,y:k,bytes:m[s][i].bytes}));
 const folds={};
 function fitScalar(rr,log){let x=rr.map(q=>log?Math.log(q.bytes):q.bytes),mu=x.reduce((a,b)=>a+b)/x.length,sd=Math.sqrt(x.reduce((a,b)=>a+(b-mu)**2,0)/x.length)||1;let z=x.map(v=>(v-mu)/sd),dif=[z[1]-z[0],z[3]-z[2]],w=(dif[0]+dif[1])/(1+dif[0]**2+dif[1]**2);return q=>w*((log?Math.log(q.bytes):q.bytes)-mu)/sd;}
 const scoreMode=(log)=>{let scores=[],fit=[];for(const q of dev){let rr=train.filter(r=>r.v!==q.v),f=fitScalar(rr,log);scores.push(f(q));if(!fit.some(a=>a.held_predicate===q.v)){let ss=rr.map(f);fit.push({held_predicate:q.v,n:rr.length,correct:ss.filter((s,i)=>Math.abs(s)>1e-8&&Number(s>0)===rr[i].y).length,reciprocal_pairs:[0,2].filter(i=>ss[i]<-1e-8&&ss[i+1]>1e-8).length});}}let pred=scores.map(s=>Math.abs(s)<=1e-8?null:Number(s>0));return {...metrics(pred),scores,fit};};
 for(const log of [false,true])folds[log?"log_bytes":"raw_bytes"]=scoreMode(log);
 const labels=(j,k)=>new Set(j.signs.map(r=>String(r[k]).normalize("NFC").trim().toLowerCase()));
 const H=labels(h,"word"),C=labels(c,"nombre");
 const pairLabels={entender:[["entender"],["no entender","no entiendo"]],gustar:[["gustar"],["no gustar"]],haber:[["haber","tener","hay / estar / tener"],["no haber","no tener","no hay / no estar / no tener"]],poder:[["poder"],["no poder"]],saber:[["saber"],["no saber"]]};
 const support=Object.fromEntries(Object.entries({HandUp:H,Cuaderno:C}).map(([s,L])=>[s,Object.fromEntries(Object.entries(pairLabels).map(([v,ss])=>[v,ss.map(q=>q.filter(w=>L.has(w)))]))]));
 const full=d.flatMap(r=>[0,1].map(k=>[...r,r[1]*r[2],k]));const rankFull=rank(full);
 const actual=Object.fromEntries(["reloj_mascaras","geometria_estatica","geometria_temporal"].map(k=>[k,Object.fromEntries(["real","static","reverse","shuffle","blank","mask_only","wrong_clip"].map(mode=>[mode,metrics(p[k][mode].predictions)]))]));
 return {prior_dev_replay:actual,metadata_control:folds,source_predicate_alias:{n,rank_additive:rank(add),rank_additive_with_polarity:rank(withY(add)),rank_interaction:rank(interaction),rank_interaction_with_polarity:rank(withY(interaction)),posthoc_oracle_not_trained:metrics(oracle),completed_factorial_rows:8,completed_factorial_rank:rankFull,min_missing_for_every_cell_both_polarities:4},catalog_counts:{HandUp:h.signs.length,Cuaderno:c.signs.length},catalog_exact_label_support:support,limits:["The file-size control is offline metadata, not an input intended for webcam.","The oracle uses the known held-out design; it is a structural counterexample, not generalization.","Labels are dictionary entries, not annotated scopes in continuous LSA. No new media opened; no signer identity verified. Exact-label search cannot exclude synonyms.","No official reserve or historical RGB bank opened. No visual training or weight file produced."]};
}
const files=process.argv.slice(2);if(files.length!==4)throw Error('expected four JSON files');
console.log(JSON.stringify(audit(...files.map(x=>JSON.parse(fs.readFileSync(x,'utf8')))),null,2));
