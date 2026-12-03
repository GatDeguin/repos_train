/* Replay: gh run view 47150884944 -R GatDeguin/repos_train --job 144411696939 --log > t70.log
   node tools/audit_t70_pair_fusion.cjs t70.log
   Historical diagnostic only. No weights or data included.
   Equal-cost fusion fixed before computing this diagnostic; no tuning. */
const fs=require("node:fs");
function audit(log) {
  const assert=(a,m)=>{if(!a)throw Error(m)};
  const results=log.split("\n").flatMap(l=>{const m=l.match(/T70_RESULT (\{.*\})/);return m?[JSON.parse(m[1])]:[]});
  const conds=["original","static","reverse","shuffle","zero"], seeds=[681203,681204], eps=1e-6;
  const get=(arm,seed,cond)=>{const a=results.filter(r=>r.arm===arm&&r.seed===seed&&r.condition===cond);assert(a.length===1,"missing/duplicate "+[arm,seed,cond]);return a[0]};
  const baseline=get("multilag",null,"original"), rows=baseline.reciprocal_prediction.pair_rows;
  const ids=rows.filter(r=>r.admitted).map(r=>r.pair);assert(rows.length===94&&ids.length===92,"pair counts");
  const map=r=>{const a=r.reciprocal_prediction.pair_rows;assert(a.length===rows.length,"length mismatch");const result={};for(let i=0;i<a.length;i++){const x=a[i],y=rows[i];assert(x.pair===y.pair&&x.recording===y.recording&&x.admitted===y.admitted&&x.coordinates===y.coordinates,"support mismatch");if(x.admitted){assert(x.costs.flat().every(Number.isFinite),"nonfinite");result[x.pair]=x.costs}}return result};
  const metric=c=>{const [[aa,ab],[ba,bb]]=c;const gaps=[ab-aa,ba-bb,ba-aa,ab-bb];return {strict:Math.min(...gaps)>eps,margin:(gaps[0]+gaps[1])/2,gap:Math.min(...gaps)}};
  const count=(m)=>{const a=ids.map(i=>metric(m[i]));return {strict:a.filter(x=>x.strict).length,assigned:a.filter(x=>x.margin>eps).length,wrong:a.filter(x=>x.margin< -eps).length,ties:a.filter(x=>Math.abs(x.margin)<=eps).length}};
  const b=map(baseline);const by={};for(const c of conds){const h=seeds.map(s=>get("hybrid",s,c)), maps=h.map(map);
    const fused=Object.fromEntries(ids.map(i=>[i,maps[0][i].map((row,j)=>row.map((v,k)=>(v+maps[1][i][j][k])/2))]));
    const checks=maps.map((m,j)=>{const q=count(m);assert(q.strict===h[j].reciprocal_prediction.strict&&q.assigned===h[j].reciprocal_prediction.assigned,"replay failed");return q});
    const groups=[...new Set(rows.map(x=>x.recording))].map(g=>{const local=rows.filter(x=>x.recording===g&&x.admitted).map(x=>x.pair);return {n:local.length,strict:local.filter(i=>metric(fused[i]).strict).length,assigned:local.filter(i=>metric(fused[i]).margin>eps).length}});
    by[c]={individual:checks,fusion:count(fused),strict_both_seeds:ids.filter(i=>maps.every(m=>metric(m[i]).strict)).length,strict_any_seed:ids.filter(i=>maps.some(m=>metric(m[i]).strict)).length,by_recording:groups,
    strict_fusion_only_vs_multilag:ids.filter(i=>metric(fused[i]).strict&&!metric(b[i]).strict).length,strict_multilag_only_vs_fusion:ids.filter(i=>!metric(fused[i]).strict&&metric(b[i]).strict).length,
    _map:fused};
  }
  const original=by.original._map, neg=conds.slice(1).map(c=>by[c]._map);
  const joint=ids.filter(i=>metric(original[i]).strict&&neg.every(m=>!metric(m[i]).strict));
  const dominates=ids.filter(i=>metric(original[i]).strict&&neg.every(m=>metric(original[i]).gap>metric(m[i]).gap+eps));
  const seedRobust=ids.filter(i=>seeds.every(s=>metric(map(get("hybrid",s,"original"))[i]).strict)&&seeds.every(s=>conds.slice(1).every(c=>!metric(map(get("hybrid",s,c))[i]).strict)));
  const horizons=baseline.forecast.mae.map((v,i)=>({baseline:v,hybrid:seeds.map(s=>get("hybrid",s,"original").forecast.mae[i]),reduction_percent:seeds.map(s=>100*(v-get("hybrid",s,"original").forecast.mae[i])/v)}));
  const wins=seeds.map(s=>Object.keys(baseline.forecast_by_recording).flatMap(g=>baseline.forecast_by_recording[g].mae.map((v,i)=>get("hybrid",s,"original").forecast_by_recording[g].mae[i]<v)).filter(Boolean).length);
  for(const c of conds)delete by[c]._map;
  return {run:47150884944,job:144411696939,commit:"c3465f961757e5e1b11353b0ca6d4250c5be5030",scope:"post-hoc historical geometry-only; fusion of costs, not of neural outputs; no new training, no test, no semantic claim",pairs_total:94,pairs_admitted:92,recordings:3,eps,horizons,recording_horizon_wins_out_of_12:wins,multilag:count(b),conditions:by,original_strict_no_control_strict:joint.length,original_strict_gap_exceeds_every_control:dominates.length,both_seeds_strict_no_seed_control_strict:seedRobust.length};
}
if(require.main===module)console.log(JSON.stringify(audit(fs.readFileSync(process.argv[2],"utf8")),null,2));
module.exports=audit;
/* Verified execution receipt:
{
  "run": 47150884944,
  "job": 144411696939,
  "commit": "c3465f961757e5e1b11353b0ca6d4250c5be5030",
  "scope": "post-hoc historical geometry-only; fusion of costs, not of neural outputs; no new training, no test, no semantic claim",
  "pairs_total": 94,
  "pairs_admitted": 92,
  "recordings": 3,
  "eps": 0.000001,
  "horizons": [
    {
      "baseline": 0.0616194290784998,
      "hybrid": [
        0.06149593353644532,
        0.06124193022822268
      ],
      "reduction_percent": [
        0.20041656325175025,
        0.6126295811605305
      ]
    },
    {
      "baseline": 0.11366593313063166,
      "hybrid": [
        0.1118103829571387,
        0.11160237106808832
      ],
      "reduction_percent": [
        1.6324593678920887,
        1.815462210803098
      ]
    },
    {
      "baseline": 0.16987707241114464,
      "hybrid": [
        0.16521101124637563,
        0.16461784543631605
      ],
      "reduction_percent": [
        2.7467280301817176,
        3.0959015835285597
      ]
    },
    {
      "baseline": 0.23782704239825633,
      "hybrid": [
        0.22773534275415824,
        0.22699168762264263
      ],
      "reduction_percent": [
        4.243293589464441,
        4.5559809626145125
      ]
    }
  ],
  "recording_horizon_wins_out_of_12": [
    11,
    12
  ],
  "multilag": {
    "strict": 7,
    "assigned": 75,
    "wrong": 17,
    "ties": 0
  },
  "conditions": {
    "original": {
      "individual": [
        {
          "strict": 12,
          "assigned": 76,
          "wrong": 16,
          "ties": 0
        },
        {
          "strict": 10,
          "assigned": 77,
          "wrong": 15,
          "ties": 0
        }
      ],
      "fusion": {
        "strict": 11,
        "assigned": 79,
        "wrong": 13,
        "ties": 0
      },
      "strict_both_seeds": 8,
      "strict_any_seed": 14,
      "by_recording": [
        {
          "n": 16,
          "strict": 0,
          "assigned": 16
        },
        {
          "n": 42,
          "strict": 5,
          "assigned": 33
        },
        {
          "n": 34,
          "strict": 6,
          "assigned": 30
        }
      ],
      "strict_fusion_only_vs_multilag": 6,
      "strict_multilag_only_vs_fusion": 2
    },
    "static": {
      "individual": [
        {
          "strict": 1,
          "assigned": 62,
          "wrong": 30,
          "ties": 0
        },
        {
          "strict": 2,
          "assigned": 59,
          "wrong": 32,
          "ties": 1
        }
      ],
      "fusion": {
        "strict": 2,
        "assigned": 57,
        "wrong": 35,
        "ties": 0
      },
      "strict_both_seeds": 1,
      "strict_any_seed": 2,
      "by_recording": [
        {
          "n": 16,
          "strict": 0,
          "assigned": 10
        },
        {
          "n": 42,
          "strict": 0,
          "assigned": 24
        },
        {
          "n": 34,
          "strict": 2,
          "assigned": 23
        }
      ],
      "strict_fusion_only_vs_multilag": 0,
      "strict_multilag_only_vs_fusion": 5
    },
    "reverse": {
      "individual": [
        {
          "strict": 2,
          "assigned": 48,
          "wrong": 44,
          "ties": 0
        },
        {
          "strict": 2,
          "assigned": 48,
          "wrong": 44,
          "ties": 0
        }
      ],
      "fusion": {
        "strict": 0,
        "assigned": 48,
        "wrong": 44,
        "ties": 0
      },
      "strict_both_seeds": 0,
      "strict_any_seed": 4,
      "by_recording": [
        {
          "n": 16,
          "strict": 0,
          "assigned": 9
        },
        {
          "n": 42,
          "strict": 0,
          "assigned": 23
        },
        {
          "n": 34,
          "strict": 0,
          "assigned": 16
        }
      ],
      "strict_fusion_only_vs_multilag": 0,
      "strict_multilag_only_vs_fusion": 7
    },
    "shuffle": {
      "individual": [
        {
          "strict": 4,
          "assigned": 64,
          "wrong": 28,
          "ties": 0
        },
        {
          "strict": 7,
          "assigned": 56,
          "wrong": 35,
          "ties": 1
        }
      ],
      "fusion": {
        "strict": 6,
        "assigned": 58,
        "wrong": 34,
        "ties": 0
      },
      "strict_both_seeds": 4,
      "strict_any_seed": 7,
      "by_recording": [
        {
          "n": 16,
          "strict": 0,
          "assigned": 10
        },
        {
          "n": 42,
          "strict": 2,
          "assigned": 25
        },
        {
          "n": 34,
          "strict": 4,
          "assigned": 23
        }
      ],
      "strict_fusion_only_vs_multilag": 5,
      "strict_multilag_only_vs_fusion": 6
    },
    "zero": {
      "individual": [
        {
          "strict": 0,
          "assigned": 0,
          "wrong": 0,
          "ties": 92
        },
        {
          "strict": 0,
          "assigned": 0,
          "wrong": 0,
          "ties": 92
        }
      ],
      "fusion": {
        "strict": 0,
        "assigned": 0,
        "wrong": 0,
        "ties": 92
      },
      "strict_both_seeds": 0,
      "strict_any_seed": 0,
      "by_recording": [
        {
          "n": 16,
          "strict": 0,
          "assigned": 0
        },
        {
          "n": 42,
          "strict": 0,
          "assigned": 0
        },
        {
          "n": 34,
          "strict": 0,
          "assigned": 0
        }
      ],
      "strict_fusion_only_vs_multilag": 0,
      "strict_multilag_only_vs_fusion": 7
    }
  },
  "original_strict_no_control_strict": 9,
  "original_strict_gap_exceeds_every_control": 11,
  "both_seeds_strict_no_seed_control_strict": 5
}
*/
