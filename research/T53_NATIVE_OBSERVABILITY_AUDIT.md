# T53 — observabilidad temporal (2026-12-03)

Auditoría ejecutada sobre el manifiesto FIT T52D de 612 clips, sin abrir geometría, referencias, DEV o TEST. Se cuentan exhaustivamente todas las posiciones posibles de ventanas hipotéticas de longitud fija en frames nativos. Dos muestras distintas son condición necesaria, no suficiente, para observar cambio. Los intervalos se ponderan tanto por posiciones como por clip; las posiciones solapadas no son observaciones independientes. Reloj regular según FPS de catálogo, sin caída de frames ni máscaras. El muestreo causal elige el primer frame que alcanza cada tick y nunca duplica frames. T51 usa 48 posiciones globales; esta auditoría modela su selección np.rint(linspace), no el resultado del clasificador. La comparación se hace en FIT históricamente expuesto y no es un banco ciego. No se estima latencia. El coste de muestras no equivale al coste computacional medido.

Reproducción: checkout del productor ac2b5bd6bcd74d4e75cb393306bd99bd978fb938, ejecutar `node t53.cjs tools/t52d_pending_fit_manifest.json` con el bloque de código guardado como t53.cjs. El blob fuente es 1f1cb58b1e0061a00d13efe56963d09ec49f16f6.

```js
// T53 temporal observability audit. Node.js, no dependencies.
function fixed(n){return [...new Set(Array.from({length:48},(_,i)=>{const x=i*(n-1)/47,k=Math.floor(x),d=x-k;return d===.5?k+(k%2):Math.round(x)}))]}
function causal(n,fps,hz){let next=0,out=[];for(let i=0;i<n;i++){if(i*hz+1e-9>=next*fps){out.push(i);next=Math.floor(i*hz/fps+1e-9)+1}}return out}
function scan(n,indices,w){if(w>n)return null;const p=new Int32Array(n+1);for(const i of indices)p[i+1]=1;for(let i=1;i<=n;i++)p[i]+=p[i-1];let any=0,two=0;for(let a=0;a+w<=n;a++){const c=p[a+w]-p[a];any+=c>=1;two+=c>=2}return {starts:n-w+1,any,two}}
function audit(m){
 let checks=0;const ck=(x,msg)=>{if(!x)throw Error(msg);checks++};
 ck(m.rows.length===612,"size");ck(new Set(m.rows.map(r=>r.id)).size===612,"ids");ck(m.rows.every(r=>r.split==="train"),"split");ck(new Set(m.rows.map(r=>r.video_ref)).size===43,"recordings");
 for(let n=1;n<=70;n++)for(const fps of [15,25,30,29.97])for(const hz of [8,16]){
  const ids=causal(n,fps,hz);ck(ids[0]===0&&ids.every((v,j)=>v<n&&(!j||v>ids[j-1])),"causal indices");
  for(const w of [1,2,3,5,10,n])if(w<=n){let a=0,b=0;for(let t=0;t+w<=n;t++){const z=ids.filter(i=>i>=t&&i<t+w).length;a+=z>=1;b+=z>=2}const q=scan(n,ids,w);ck(q.any===a&&q.two===b,"scan vs brute")}
 }
 const result={};
 for(const mode of ["fixed48","causal8Hz","causal16Hz"]){
  const sums={samples:0,nominal_slots:0,clips_with_gap_over_250ms:0,max_gap_seconds:0,events:{}};
  for(const d of [.1,.25,.5,1])sums.events[d]={eligible_clips:0,starts:0,any:0,two:0,macro_any_sum:0,macro_two_sum:0};
  for(const r of m.rows){const n=Number(r.n_frames),fps=Number(r.fps);ck(Number.isInteger(n)&&n>0&&Number.isFinite(fps)&&fps>0,"clock");
   const ids=mode==="fixed48"?fixed(n):causal(n,fps,mode==="causal8Hz"?8:16);
   ck(ids.every((x,j)=>x>=0&&x<n&&(!j||x>ids[j-1])),"indices");
   sums.samples+=ids.length;sums.nominal_slots+=mode==="fixed48"?48:ids.length;
   let maxGap=0;for(let j=1;j<ids.length;j++)maxGap=Math.max(maxGap,(ids[j]-ids[j-1])/fps);
   sums.max_gap_seconds=Math.max(sums.max_gap_seconds,maxGap);sums.clips_with_gap_over_250ms+=maxGap>.25+1e-9;
   for(const d of [.1,.25,.5,1]){const w=Math.max(1,Math.ceil(d*fps-1e-9)),q=scan(n,ids,w);if(!q)continue;const e=sums.events[d];e.eligible_clips++;e.starts+=q.starts;e.any+=q.any;e.two+=q.two;e.macro_any_sum+=q.any/q.starts;e.macro_two_sum+=q.two/q.starts;}
  }
  for(const e of Object.values(sums.events)){e.micro_any=e.any/e.starts;e.micro_two=e.two/e.starts;e.macro_any=e.macro_any_sum/e.eligible_clips;e.macro_two=e.macro_two_sum/e.eligible_clips;delete e.macro_any_sum;delete e.macro_two_sum}
  result[mode]=sums;
 }
 const native=m.rows.reduce((a,r)=>a+Number(r.n_frames),0);ck(native===423585,"native count");
 for(const d of [.1,.25,.5,1]){ck(result.fixed48.events[d].starts===result.causal16Hz.events[d].starts,"same denominator");ck(result.causal16Hz.events[d].starts===result.causal8Hz.events[d].starts,"same denominator")}
 return {clips:m.rows.length,recordings:43,native_frames:native,checks,result,scope:"metadata-only hypothetical event windows; assumes all native frames exist; not visibility, motion, training or linguistic accuracy; event lengths are ceil(seconds*fps) consecutive native frames; gaps between retained samples only"};
}
if(typeof module!=="undefined")module.exports={audit,fixed,causal,scan};
if(typeof require!=="undefined"&&typeof module!=="undefined"&&require.main===module){const fs=require("node:fs");console.log(JSON.stringify(audit(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2))}
```

## Resultado ejecutado

```json
{
  "stage": "T53",
  "source": {
    "repo": "GatDeguin/repos_train",
    "commit": "ac2b5bd6bcd74d4e75cb393306bd99bd978fb938",
    "path": "tools/t52d_pending_fit_manifest.json",
    "blob": "1f1cb58b1e0061a00d13efe56963d09ec49f16f6",
    "run": 47043853126
  },
  "clips": 612,
  "recordings": 43,
  "native_frames": 423585,
  "checks": 7477,
  "result": {
    "fixed48": {
      "samples": 29285,
      "nominal_slots": 29376,
      "clips_with_gap_over_250ms": 515,
      "max_gap_seconds": 1.9333333333333333,
      "events": {
        "1": {
          "eligible_clips": 612,
          "starts": 405879,
          "any": 400610,
          "two": 283412,
          "micro_any": 0.9870182985569591,
          "micro_two": 0.6982672175697683,
          "macro_any": 0.9958418986817194,
          "macro_two": 0.8064546239274941
        },
        "0.1": {
          "eligible_clips": 612,
          "starts": 422361,
          "any": 79420,
          "two": 4896,
          "micro_any": 0.18803819481438863,
          "micro_two": 0.011591979373095527,
          "macro_any": 0.3102518010292839,
          "macro_two": 0.12066664897490019
        },
        "0.25": {
          "eligible_clips": 612,
          "starts": 419315,
          "any": 197129,
          "two": 6899,
          "micro_any": 0.4701215076970774,
          "micro_two": 0.01645302457579624,
          "macro_any": 0.5682056602454942,
          "macro_two": 0.1561716763932769
        },
        "0.5": {
          "eligible_clips": 612,
          "starts": 415038,
          "any": 349907,
          "two": 18437,
          "micro_any": 0.8430722006177748,
          "micro_two": 0.044422438427324726,
          "macro_any": 0.9006217396115475,
          "macro_two": 0.1902652570103491
        }
      }
    },
    "causal8Hz": {
      "samples": 113501,
      "nominal_slots": 113501,
      "clips_with_gap_over_250ms": 0,
      "max_gap_seconds": 0.13346680013346682,
      "events": {
        "1": {
          "eligible_clips": 612,
          "starts": 405879,
          "any": 405879,
          "two": 405879,
          "micro_any": 1,
          "micro_two": 1,
          "macro_any": 1,
          "macro_two": 1
        },
        "0.1": {
          "eligible_clips": 612,
          "starts": 422361,
          "any": 338816,
          "two": 0,
          "micro_any": 0.8021952784466369,
          "micro_two": 0,
          "macro_any": 0.8014272765152285,
          "macro_two": 0
        },
        "0.25": {
          "eligible_clips": 612,
          "starts": 419315,
          "any": 419315,
          "two": 419315,
          "micro_any": 1,
          "micro_two": 1,
          "macro_any": 1,
          "macro_two": 1
        },
        "0.5": {
          "eligible_clips": 612,
          "starts": 415038,
          "any": 415038,
          "two": 415038,
          "micro_any": 1,
          "micro_two": 1,
          "macro_any": 1,
          "macro_two": 1
        }
      }
    },
    "causal16Hz": {
      "samples": 226701,
      "nominal_slots": 226701,
      "clips_with_gap_over_250ms": 0,
      "max_gap_seconds": 0.08333333333333333,
      "events": {
        "1": {
          "eligible_clips": 612,
          "starts": 405879,
          "any": 405879,
          "two": 405879,
          "micro_any": 1,
          "micro_two": 1,
          "macro_any": 1,
          "macro_two": 1
        },
        "0.1": {
          "eligible_clips": 612,
          "starts": 422361,
          "any": 422361,
          "two": 255550,
          "micro_any": 1,
          "micro_two": 0.6050511292472553,
          "macro_any": 1,
          "macro_two": 0.6043565927088017
        },
        "0.25": {
          "eligible_clips": 612,
          "starts": 419315,
          "any": 419315,
          "two": 419315,
          "micro_any": 1,
          "micro_two": 1,
          "macro_any": 1,
          "macro_two": 1
        },
        "0.5": {
          "eligible_clips": 612,
          "starts": 415038,
          "any": 415038,
          "two": 415038,
          "micro_any": 1,
          "micro_two": 1,
          "macro_any": 1,
          "macro_two": 1
        }
      }
    }
  },
  "scope": "metadata-only hypothetical event windows; assumes all native frames exist; not visibility, motion, training or linguistic accuracy; event lengths are ceil(seconds*fps) consecutive native frames; gaps between retained samples only",
  "decision": "Prioritize physical-time windows and bounded state before any further whole-caption objective. 16Hz is a proposed engineering baseline, not a selected model; 100ms events still often have only one sample. Retain native timestamps and use masks/continuity; compare 8/16/native on separate validation, duration/mask and visual controls. No new source bytes, no DEV/TEST, no model training, no promotion, no Actions dispatch."
}
```
