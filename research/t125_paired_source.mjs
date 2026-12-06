// T125: metadata-only audit, not a visual model. Node >=18.
import fs from 'node:fs';
const videoList=["gustar","gustar-no","poder","poder-no","tener / haber","tener-no / haber-no","saber","saber-no","entender","entender-no"];
function audit(dic,videoList){
 const defs=[["entender","Entender","No entender","entender","entender-no",true],["gustar","Gustar","No gustar","gustar","gustar-no",true],["haber_tener","Hay / Estar / Tener","No hay / No estar / No tener","tener / haber","tener-no / haber-no",false],["poder",null,null,"poder","poder-no",true],["saber",null,null,"saber","saber-no",true]];
 const rows=[];
 for(const [p,cp,cn,vp,vn,unambiguous] of defs){
   for(const [source,list,names] of [["cuaderno",dic.signs.map(x=>x.nombre),[cp,cn]],["video",videoList,[vp,vn]]]){
     if(names.includes(null))continue;
     const idx=names.map(n=>list.indexOf(n));if(idx.some(i=>i<0))throw Error("missing "+p);
     if(idx[0]===idx[1])throw Error("duplicate");
     for(let y=0;y<2;y++)rows.push({source,p,y,order:idx[y]>idx[1-y]?1:0,index:idx[y],unambiguous,entry:source==="cuaderno"?dic.signs[idx[y]].id:null});
   }
 }
 function metrics(rows,pred){
  const n=rows.length,correct=rows.filter((r,i)=>r.y===pred[i]).length,covered=pred.filter(x=>x!==null).length;
  const pairs=new Map();rows.forEach((r,i)=>{const k=r.source+"/"+r.p;const a=pairs.get(k)||[];a.push(r.y===pred[i]);pairs.set(k,a)});
  const f1=[0,1].map(c=>{let tp=0,fp=0,fn=0;rows.forEach((r,i)=>{if(r.y===c&&pred[i]===c)tp++;if(r.y!==c&&pred[i]===c)fp++;if(r.y===c&&pred[i]!==c)fn++});return 2*tp/(2*tp+fp+fn||1)});
  return {n,correct,coverage:covered/n,conditional_accuracy:covered?correct/covered:null,macro_f1:(f1[0]+f1[1])/2,reciprocal:[...pairs.values()].filter(x=>x.length===2&&x.every(Boolean)).length,pairs:pairs.size,pred};
 }
 function orderFit(train,test){let a=0,b=0;for(const r of train){a+=Number(r.order===r.y);b+=Number(1-r.order===r.y)}return test.map(r=>a===b?null:a>b?r.order:1-r.order)}
 const shared=rows.filter(r=>r.unambiguous&&["entender","gustar"].includes(r.p));
 const loo=rows.map(r=>orderFit(rows.filter(t=>t.p!==r.p),[r])[0]);
 const loso=shared.map(r=>orderFit(shared.filter(t=>t.source!==r.source),[r])[0]);
 const sharedCellCounts=Object.fromEntries([...new Set(shared.map(r=>r.source+"/"+r.p))].map(k=>[k,[0,1].map(y=>shared.filter(r=>r.source+"/"+r.p===k&&r.y===y).length)]));
 const result={rows,sharedCellCounts,all_list_order_leave_predicate_out:metrics(rows,loo),shared_list_order_leave_source_out:metrics(shared,loso),shared_constant_affirmative:metrics(shared,shared.map(()=>0)),shared_source_predicate_oracle_ceiling:{correct:shared.length/2,n:shared.length,reciprocal:0},admitted_visual_clips:0,admitted_scope_pairs:0};
 if(result.all_list_order_leave_predicate_out.correct!==rows.length||result.shared_list_order_leave_source_out.correct!==shared.length)throw Error("ordering hypothesis falsified");
 return result;
}
const result=audit(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),videoList);
console.log(JSON.stringify(result,null,2));
