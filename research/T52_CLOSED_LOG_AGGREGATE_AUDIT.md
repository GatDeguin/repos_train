# T52 closed-run aggregate audit (2026-12-03)

Read-only analysis of actual producer job logs; no new training, no DEV/TEST, no model promotion. CAL was used to select checkpoints. Ranking is one-direction teacher-forced source preference, not semantic accuracy or reciprocal evidence. Equalized nuisance inputs tie by construction; they do not prove absence of geometric recording/identity shortcuts. All comparisons descriptive, not independent trials; no p-values. No per-item predictions or checkpoint bytes accessed. The original source SHA and checkpoint hashes are recorded in the output. To reproduce, save raw producer logs from the linked job as t52.log; copy the JS below to audit.cjs and run `node audit.cjs t52.log`. No corpus, text references, encrypted envelopes or predictions are copied here.

```js
function audit(s){
 const grab=tag=>s.split("\n").flatMap(l=>{const k=l.indexOf("Z "+tag+" ");return k<0?[]:[JSON.parse(l.slice(k+tag.length+3))]});
 const cal=grab("T52_CAL"),paired=grab("T52_CAL_PAIRED"),baseline=grab("T52_BASELINE"),frozen=grab("T52_FROZEN")[0],complete=grab("T52_COMPLETE")[0];
 const assert=(ok,msg)=>{if(!ok)throw Error(msg)};
 assert(cal.length===96&&paired.length===12&&baseline.length===2,"counts");
 const rows=cal.filter(x=>x.condition==="original").map(x=>{
 const controls=cal.filter(y=>y.model===x.model&&y.condition!=="original");
 assert(controls.length===7&&new Set(controls.map(y=>y.condition)).size===7,"controls");
 for(const y of [x,...controls])assert(y.clips===144&&y.ref_words===2049&&y.ref_characters===12115&&Math.abs(y.wer-y.word_edits/y.ref_words)<1e-10&&Math.abs(y.cer-y.character_edits/y.ref_characters)<1e-10,"denominator/metric");
 const p=paired.find(y=>y.model===x.model);assert(p.wins+p.ties+p.losses===144&&Math.abs((p.wins+p.ties/2)/144-p.ranking_half_credit_ties)<1e-10,"rank");
 return {model:x.model,epoch:frozen[x.model].selected_epoch,checkpoint:frozen[x.model].sha256,wer:x.wer,cer:x.cer,chrfpp:x.chrfpp,bleu4:x.bleu4,exact:x.exact,eos:x.eos,coverage:x.coverage,abstentions:x.abstentions,rank:p.ranking_half_credit_ties,wins:p.wins,ties:p.ties,margin:p.mean_margin,controls:Object.fromEntries(controls.map(y=>[y.condition,{wer:y.wer,cer:y.cer,chrfpp:y.chrfpp,bleu4:y.bleu4,exact:y.exact,eos:y.eos,edits:y.word_edits}])),wer_beats_all:controls.every(y=>x.wer<y.wer),chrf_beats_all:controls.every(y=>x.chrfpp>y.chrfpp)};
 });
 assert(rows.length===12&&new Set(rows.map(x=>x.model)).size===12,"models");
 const contrasts=rows.filter(x=>x.model.includes("_contrast_")).map(x=>{const b=rows.find(y=>y.model===x.model.replace("_contrast_","_ce_"));return {model:x.model,delta_wins:x.wins-b.wins,delta_rank:x.rank-b.rank,delta_margin:x.margin-b.margin,delta_wer:x.wer-b.wer,delta_chrf:x.chrfpp-b.chrfpp,delta_eos:x.eos-b.eos}});
 return {source:{job:144025057087,run:47039823279,sha:"0362510b6bc07471b1bec4161e3aef3bb889c45d"},complete,counts:{cal:cal.length,paired:paired.length,baselines:baseline.length},rows,contrasts,baseline,summary:{visual_models:rows.filter(x=>!x.model.endsWith("nuisance")).length,visual_wer_beats_all:rows.filter(x=>!x.model.endsWith("nuisance")&&x.wer_beats_all).map(x=>x.model),visual_chrf_beats_all:rows.filter(x=>!x.model.endsWith("nuisance")&&x.chrf_beats_all).map(x=>x.model),visual_both_beats_all:rows.filter(x=>!x.model.endsWith("nuisance")&&x.wer_beats_all&&x.chrf_beats_all).map(x=>x.model)}};
}
const fs=require('node:fs'); console.log(JSON.stringify(audit(fs.readFileSync(process.argv[2],'utf8')),null,2));
```

## Executed results

```json
{
  "source": {
    "job": 144025057087,
    "run": 47039823279,
    "sha": "0362510b6bc07471b1bec4161e3aef3bb889c45d"
  },
  "complete": {
    "fit": 4150,
    "cal": 144,
    "models": 12,
    "dev_opened": false,
    "test_opened": false,
    "promoted": false,
    "scope": "historical CAL assessment only; no robust semantic claim without subsequent evidence",
    "artifact_sha256": "3907e9afd35005ff5a99e70a64bfa594e73a25f6a73671186d7383121b442590",
    "artifact_bytes": 14158067
  },
  "counts": {
    "cal": 96,
    "paired": 12,
    "baselines": 2
  },
  "rows": [
    {
      "model": "511203_ce_relation",
      "epoch": 12,
      "checkpoint": "22a00be54e547dbb7e6ba1596bf7f6f38d7c9b4cf2369be012dd40034d385f6b",
      "wer": 1.774524158125915,
      "cer": 1.3522905489063144,
      "chrfpp": 6.406918265713969,
      "bleu4": 0.6633521556248115,
      "exact": 1,
      "eos": 118,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5625,
      "wins": 81,
      "ties": 0,
      "margin": 0.02673999634053972,
      "controls": {
        "zero": {
          "wer": 2.660810151293314,
          "cer": 1.685596368138671,
          "chrfpp": 4.38590007612318,
          "bleu4": 0.21762190258840036,
          "exact": 1,
          "eos": 27,
          "edits": 5452
        },
        "static": {
          "wer": 2.1107857491459248,
          "cer": 1.5100288898060257,
          "chrfpp": 5.503091187793659,
          "bleu4": 0.29986315104023936,
          "exact": 1,
          "eos": 74,
          "edits": 4325
        },
        "shuffle": {
          "wer": 1.3977550024402148,
          "cer": 1.052166735451919,
          "chrfpp": 6.114871428091022,
          "bleu4": 0.5942198792980093,
          "exact": 0,
          "eos": 125,
          "edits": 2864
        },
        "mask_shuffle": {
          "wer": 1.4919472913616398,
          "cer": 1.1358646306231943,
          "chrfpp": 6.07489688885191,
          "bleu4": 0.5090615908864241,
          "exact": 0,
          "eos": 124,
          "edits": 3057
        },
        "reverse": {
          "wer": 1.4929233772571986,
          "cer": 1.1385885266198927,
          "chrfpp": 6.859156535159676,
          "bleu4": 0.5294275201252969,
          "exact": 0,
          "eos": 120,
          "edits": 3059
        },
        "wrong_source": {
          "wer": 1.693509028794534,
          "cer": 1.2480396203054065,
          "chrfpp": 6.367460311095997,
          "bleu4": 0.4729949600446999,
          "exact": 1,
          "eos": 118,
          "edits": 3470
        },
        "blank": {
          "wer": 0.9819424109321621,
          "cer": 0.8687577383408998,
          "chrfpp": 5.180176579905078,
          "bleu4": 0.5651876499135885,
          "exact": 0,
          "eos": 144,
          "edits": 2012
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511204_ce_relation",
      "epoch": 11,
      "checkpoint": "866061a3ce45544196ffdac8347893d7ccd80961c483f2785f011ffddb82ebba",
      "wer": 1.2293801854563202,
      "cer": 1.047544366487825,
      "chrfpp": 9.106619859171266,
      "bleu4": 0.5440686186651597,
      "exact": 0,
      "eos": 138,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5694444444444444,
      "wins": 82,
      "ties": 0,
      "margin": 0.020925135248237185,
      "controls": {
        "zero": {
          "wer": 1.0707662274280136,
          "cer": 0.9467602146099876,
          "chrfpp": 6.677917031974517,
          "bleu4": 0.1615824314682829,
          "exact": 0,
          "eos": 143,
          "edits": 2194
        },
        "static": {
          "wer": 1.4289897510980967,
          "cer": 1.204622368964094,
          "chrfpp": 10.684098627102614,
          "bleu4": 0.21132008067984012,
          "exact": 0,
          "eos": 133,
          "edits": 2928
        },
        "shuffle": {
          "wer": 1.1044411908247926,
          "cer": 0.9803549319026,
          "chrfpp": 6.182443670323078,
          "bleu4": 0.1300034088818926,
          "exact": 0,
          "eos": 138,
          "edits": 2263
        },
        "mask_shuffle": {
          "wer": 1.1078574914592485,
          "cer": 0.9835740817168799,
          "chrfpp": 5.81738393297104,
          "bleu4": 0.11835420603042605,
          "exact": 0,
          "eos": 139,
          "edits": 2270
        },
        "reverse": {
          "wer": 1.3904343582235237,
          "cer": 1.2132067684688403,
          "chrfpp": 7.872806488855552,
          "bleu4": 0.5346007467294318,
          "exact": 0,
          "eos": 133,
          "edits": 2849
        },
        "wrong_source": {
          "wer": 1.1088335773548073,
          "cer": 0.9401568303755675,
          "chrfpp": 9.0685880132275,
          "bleu4": 0.16283250553137843,
          "exact": 0,
          "eos": 141,
          "edits": 2272
        },
        "blank": {
          "wer": 0.9995119570522206,
          "cer": 0.8822121337185308,
          "chrfpp": 4.203773772793128,
          "bleu4": 0.3401801333831969,
          "exact": 0,
          "eos": 144,
          "edits": 2048
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511203_contrast_relation",
      "epoch": 11,
      "checkpoint": "d4b23f5736a66088f9d7b65a0689a5f6cc1ebf9c81ea038e8d7d4b6623013afe",
      "wer": 1.48365056124939,
      "cer": 1.2054477919933966,
      "chrfpp": 6.431859244637319,
      "bleu4": 0.5080102805327931,
      "exact": 0,
      "eos": 120,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5277777777777778,
      "wins": 76,
      "ties": 0,
      "margin": 0.052829771406120725,
      "controls": {
        "zero": {
          "wer": 1.5836993655441678,
          "cer": 1.2850185720181593,
          "chrfpp": 6.852735806847904,
          "bleu4": 0.2701917104118588,
          "exact": 0,
          "eos": 107,
          "edits": 3245
        },
        "static": {
          "wer": 2.5461200585651538,
          "cer": 1.87536112257532,
          "chrfpp": 8.256854141549905,
          "bleu4": 0.07319897678483255,
          "exact": 0,
          "eos": 70,
          "edits": 5217
        },
        "shuffle": {
          "wer": 1.242557345046364,
          "cer": 1.0913743293437888,
          "chrfpp": 4.411313658444599,
          "bleu4": 0.13493503733389586,
          "exact": 0,
          "eos": 130,
          "edits": 2546
        },
        "mask_shuffle": {
          "wer": 1.3030746705710103,
          "cer": 1.1040033016921171,
          "chrfpp": 4.737188566102903,
          "bleu4": 0.14504465061073396,
          "exact": 0,
          "eos": 125,
          "edits": 2670
        },
        "reverse": {
          "wer": 1.3357735480722304,
          "cer": 1.09178704085844,
          "chrfpp": 6.013405078654163,
          "bleu4": 0.38702980906178086,
          "exact": 0,
          "eos": 122,
          "edits": 2737
        },
        "wrong_source": {
          "wer": 1.3733528550512446,
          "cer": 1.1188609162195626,
          "chrfpp": 6.0280934297221584,
          "bleu4": 0.4135633001888272,
          "exact": 0,
          "eos": 122,
          "edits": 2814
        },
        "blank": {
          "wer": 1.2113225963884822,
          "cer": 1.2372265786215435,
          "chrfpp": 3.7299758167074772,
          "bleu4": 0.8725229237008634,
          "exact": 0,
          "eos": 133,
          "edits": 2482
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511204_contrast_relation",
      "epoch": 11,
      "checkpoint": "97f966cc2b4cb82b986949ad8dade3179958e2768a0ea839b8459ed59a204ba4",
      "wer": 1.1293313811615422,
      "cer": 1.0077589764754438,
      "chrfpp": 7.613391229577765,
      "bleu4": 0.5168460338591961,
      "exact": 0,
      "eos": 138,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5694444444444444,
      "wins": 82,
      "ties": 0,
      "margin": 0.05002271384000778,
      "controls": {
        "zero": {
          "wer": 1.9692532942898975,
          "cer": 1.4728023111844821,
          "chrfpp": 10.11751857077573,
          "bleu4": 0.15052642260433644,
          "exact": 0,
          "eos": 110,
          "edits": 4035
        },
        "static": {
          "wer": 1.6178623718887262,
          "cer": 1.4182418489475856,
          "chrfpp": 9.194112882605546,
          "bleu4": 0.18334980741820212,
          "exact": 0,
          "eos": 127,
          "edits": 3315
        },
        "shuffle": {
          "wer": 1.1234748657881894,
          "cer": 0.9782088320264135,
          "chrfpp": 6.061295305874155,
          "bleu4": 0.23051321919726286,
          "exact": 0,
          "eos": 139,
          "edits": 2302
        },
        "mask_shuffle": {
          "wer": 1.0697901415324549,
          "cer": 0.9513825835740817,
          "chrfpp": 5.611993918377329,
          "bleu4": 0.14004648276777645,
          "exact": 0,
          "eos": 139,
          "edits": 2192
        },
        "reverse": {
          "wer": 1.0815031722791606,
          "cer": 0.9607098638052002,
          "chrfpp": 6.9232294585982785,
          "bleu4": 0.5768318268296647,
          "exact": 0,
          "eos": 140,
          "edits": 2216
        },
        "wrong_source": {
          "wer": 1.2684236212786726,
          "cer": 1.126207181180355,
          "chrfpp": 7.161926141994216,
          "bleu4": 0.3717550254378866,
          "exact": 0,
          "eos": 135,
          "edits": 2599
        },
        "blank": {
          "wer": 3.8526110297706198,
          "cer": 3.437309120924474,
          "chrfpp": 3.93560333032844,
          "bleu4": 0.15016846565832134,
          "exact": 0,
          "eos": 19,
          "edits": 7894
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511203_ce_raw",
      "epoch": 12,
      "checkpoint": "40da40553e89d60fda839d2f7920be2db8a39e98cf3193b50cd2c1b2e87ddf63",
      "wer": 1.471449487554905,
      "cer": 1.1558398679323154,
      "chrfpp": 6.688397963911248,
      "bleu4": 0.848574450530131,
      "exact": 1,
      "eos": 126,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5972222222222222,
      "wins": 86,
      "ties": 0,
      "margin": 0.02133953074614207,
      "controls": {
        "zero": {
          "wer": 1.1981454367984383,
          "cer": 1.078085018572018,
          "chrfpp": 4.449826704631789,
          "bleu4": 0.4790570790093498,
          "exact": 1,
          "eos": 135,
          "edits": 2455
        },
        "static": {
          "wer": 1.5329428989751097,
          "cer": 1.3013619479983491,
          "chrfpp": 4.920601355522912,
          "bleu4": 0.5860108987917144,
          "exact": 1,
          "eos": 121,
          "edits": 3141
        },
        "shuffle": {
          "wer": 1.214738897022938,
          "cer": 1.0319438712340074,
          "chrfpp": 5.302318968758138,
          "bleu4": 0.4620528979248765,
          "exact": 0,
          "eos": 134,
          "edits": 2489
        },
        "mask_shuffle": {
          "wer": 1.0815031722791606,
          "cer": 0.9298390425092861,
          "chrfpp": 5.20572408748619,
          "bleu4": 0.36505896506957103,
          "exact": 0,
          "eos": 137,
          "edits": 2216
        },
        "reverse": {
          "wer": 1.1102977061981454,
          "cer": 0.9287659925711927,
          "chrfpp": 5.959332431811642,
          "bleu4": 0.6457077345998119,
          "exact": 1,
          "eos": 133,
          "edits": 2275
        },
        "wrong_source": {
          "wer": 1.4738897022938018,
          "cer": 1.1585637639290136,
          "chrfpp": 5.750139102832848,
          "bleu4": 0.4937832472810263,
          "exact": 0,
          "eos": 126,
          "edits": 3020
        },
        "blank": {
          "wer": 1.207418252806247,
          "cer": 1.00330169211721,
          "chrfpp": 6.0577261972347864,
          "bleu4": 1.5446942821226366,
          "exact": 0,
          "eos": 135,
          "edits": 2474
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": true
    },
    {
      "model": "511204_ce_raw",
      "epoch": 12,
      "checkpoint": "f92907074a62c0143d83f6397aac209e13ab807a8c08580fba538339a76efa95",
      "wer": 0.977061981454368,
      "cer": 0.8318613289310772,
      "chrfpp": 8.594754524779319,
      "bleu4": 0.16949409349624517,
      "exact": 0,
      "eos": 144,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.625,
      "wins": 90,
      "ties": 0,
      "margin": 0.04695921722385618,
      "controls": {
        "zero": {
          "wer": 1.0161054172767203,
          "cer": 0.9470078415187784,
          "chrfpp": 4.591611666164112,
          "bleu4": 0.0672174809819645,
          "exact": 0,
          "eos": 143,
          "edits": 2082
        },
        "static": {
          "wer": 0.9755978526110298,
          "cer": 0.8102352455633512,
          "chrfpp": 10.53192418948833,
          "bleu4": 0.19650185371183146,
          "exact": 0,
          "eos": 144,
          "edits": 1999
        },
        "shuffle": {
          "wer": 1.0424597364568082,
          "cer": 0.8929426330994634,
          "chrfpp": 6.4892226964395405,
          "bleu4": 0.21422971407656527,
          "exact": 0,
          "eos": 142,
          "edits": 2136
        },
        "mask_shuffle": {
          "wer": 1.0307467057101025,
          "cer": 0.9033429632686752,
          "chrfpp": 6.456290888927478,
          "bleu4": 0.10330650202813794,
          "exact": 0,
          "eos": 142,
          "edits": 2112
        },
        "reverse": {
          "wer": 1.0102489019033676,
          "cer": 0.8743706149401568,
          "chrfpp": 7.559361705702063,
          "bleu4": 0.1197343305340713,
          "exact": 0,
          "eos": 143,
          "edits": 2070
        },
        "wrong_source": {
          "wer": 0.972181551976574,
          "cer": 0.8347503095336359,
          "chrfpp": 8.059272858562467,
          "bleu4": 0.15866011732117974,
          "exact": 0,
          "eos": 144,
          "edits": 1992
        },
        "blank": {
          "wer": 2.9775500244021473,
          "cer": 3.0235245563351216,
          "chrfpp": 6.236156997719963,
          "bleu4": 0.05102342492967939,
          "exact": 0,
          "eos": 73,
          "edits": 6101
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511203_contrast_raw",
      "epoch": 11,
      "checkpoint": "a5c9515808c4fc863642fd3b5d8b347bbdf59dc4b67d35361c9eb41749f7cb75",
      "wer": 1.3343094192288922,
      "cer": 1.0926950061906726,
      "chrfpp": 6.44485954538737,
      "bleu4": 0.8954664911778482,
      "exact": 1,
      "eos": 120,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5625,
      "wins": 81,
      "ties": 0,
      "margin": 0.050105596582094826,
      "controls": {
        "zero": {
          "wer": 4.857491459248414,
          "cer": 2.9257119273627734,
          "chrfpp": 6.665241323676388,
          "bleu4": 0.07625129902891631,
          "exact": 0,
          "eos": 9,
          "edits": 9953
        },
        "static": {
          "wer": 1.8584675451439727,
          "cer": 1.488155179529509,
          "chrfpp": 6.625649030892836,
          "bleu4": 0.07975573867272852,
          "exact": 0,
          "eos": 70,
          "edits": 3808
        },
        "shuffle": {
          "wer": 1.241093216203026,
          "cer": 1.0405282707387535,
          "chrfpp": 5.350229026051585,
          "bleu4": 0.1719986836401352,
          "exact": 0,
          "eos": 130,
          "edits": 2543
        },
        "mask_shuffle": {
          "wer": 1.2733040507564666,
          "cer": 1.071811803549319,
          "chrfpp": 5.714523333548316,
          "bleu4": 0.25932899300245066,
          "exact": 0,
          "eos": 129,
          "edits": 2609
        },
        "reverse": {
          "wer": 1.1595900439238653,
          "cer": 1.0102352455633512,
          "chrfpp": 6.014096945264861,
          "bleu4": 0.41632012611205316,
          "exact": 0,
          "eos": 120,
          "edits": 2376
        },
        "wrong_source": {
          "wer": 1.3875061005368472,
          "cer": 1.1475030953363599,
          "chrfpp": 5.620536429831116,
          "bleu4": 0.5137234942110224,
          "exact": 0,
          "eos": 125,
          "edits": 2843
        },
        "blank": {
          "wer": 0.9960956564177648,
          "cer": 0.9058192323565828,
          "chrfpp": 3.821276103273869,
          "bleu4": 0.48875963504494124,
          "exact": 0,
          "eos": 144,
          "edits": 2041
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511204_contrast_raw",
      "epoch": 11,
      "checkpoint": "64308d0c4eca2dce22390a8b04a1cabdf026224a21c514610ce81a5e36e621b3",
      "wer": 1.2757442654953637,
      "cer": 1.0939331407346264,
      "chrfpp": 7.398422621072394,
      "bleu4": 0.5022619704309272,
      "exact": 0,
      "eos": 136,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5763888888888888,
      "wins": 83,
      "ties": 0,
      "margin": 0.05330324421326319,
      "controls": {
        "zero": {
          "wer": 3.121522693997072,
          "cer": 2.991415600495254,
          "chrfpp": 4.806188914142509,
          "bleu4": 0.09052398091835712,
          "exact": 0,
          "eos": 76,
          "edits": 6396
        },
        "static": {
          "wer": 1.009760858955588,
          "cer": 0.8765167148163434,
          "chrfpp": 7.557260559748697,
          "bleu4": 0.37340263995224426,
          "exact": 1,
          "eos": 143,
          "edits": 2069
        },
        "shuffle": {
          "wer": 1.1469009272816009,
          "cer": 0.9942220387948824,
          "chrfpp": 6.259008473656952,
          "bleu4": 0.4554306911277831,
          "exact": 0,
          "eos": 139,
          "edits": 2350
        },
        "mask_shuffle": {
          "wer": 1.050756466569058,
          "cer": 0.9108543128353281,
          "chrfpp": 6.657220700847348,
          "bleu4": 0.5789606264113788,
          "exact": 0,
          "eos": 142,
          "edits": 2153
        },
        "reverse": {
          "wer": 1.0400195217179111,
          "cer": 0.8799834915394139,
          "chrfpp": 7.349270024954096,
          "bleu4": 0.30667481026518567,
          "exact": 0,
          "eos": 142,
          "edits": 2131
        },
        "wrong_source": {
          "wer": 1.4446071254270376,
          "cer": 1.237391663227404,
          "chrfpp": 6.647135711450438,
          "bleu4": 0.17271297499659993,
          "exact": 0,
          "eos": 132,
          "edits": 2960
        },
        "blank": {
          "wer": 1.1010248901903368,
          "cer": 0.9106892282294676,
          "chrfpp": 7.687133566718857,
          "bleu4": 1.5553349911637415,
          "exact": 0,
          "eos": 131,
          "edits": 2256
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511203_ce_nuisance",
      "epoch": 12,
      "checkpoint": "8f52138e6b176d2db5a6bde91c8af6a753d418d7d51bcd858339c890088a722c",
      "wer": 5.1810639336261595,
      "cer": 4.856624019810153,
      "chrfpp": 5.720046240527591,
      "bleu4": 0.054215903400567846,
      "exact": 0,
      "eos": 16,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5,
      "wins": 0,
      "ties": 144,
      "margin": 0,
      "controls": {
        "zero": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "static": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "shuffle": {
          "wer": 5.375305026842362,
          "cer": 5.0575319851423854,
          "chrfpp": 5.704895273940576,
          "bleu4": 0.08685553247863685,
          "exact": 0,
          "eos": 11,
          "edits": 11014
        },
        "mask_shuffle": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "reverse": {
          "wer": 5.243045387994144,
          "cer": 4.9257944696657034,
          "chrfpp": 5.7012511315981245,
          "bleu4": 0.08962312413922789,
          "exact": 0,
          "eos": 14,
          "edits": 10743
        },
        "wrong_source": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "blank": {
          "wer": 0.9838945827232797,
          "cer": 0.8945109368551383,
          "chrfpp": 4.264218008112429,
          "bleu4": 0.043190296055948284,
          "exact": 0,
          "eos": 144,
          "edits": 2016
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511204_ce_nuisance",
      "epoch": 11,
      "checkpoint": "39489145200c30ced33e5eae748b8c7478549b7c5de5c42829a29c65266ad1a8",
      "wer": 0.9834065397755003,
      "cer": 0.8389599669830788,
      "chrfpp": 6.626298778314996,
      "bleu4": 0.06090780589125656,
      "exact": 0,
      "eos": 144,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5,
      "wins": 0,
      "ties": 144,
      "margin": 0,
      "controls": {
        "zero": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "static": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "shuffle": {
          "wer": 0.9873108833577355,
          "cer": 0.8493602971522906,
          "chrfpp": 5.941002284195591,
          "bleu4": 0.06033686591783305,
          "exact": 0,
          "eos": 144,
          "edits": 2023
        },
        "mask_shuffle": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "reverse": {
          "wer": 0.9931673987310884,
          "cer": 0.8638052001650846,
          "chrfpp": 5.390810056189353,
          "bleu4": 0.057599344899065597,
          "exact": 0,
          "eos": 144,
          "edits": 2035
        },
        "wrong_source": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "blank": {
          "wer": 0.9941434846266471,
          "cer": 0.9026826248452332,
          "chrfpp": 4.016169683599025,
          "bleu4": 0.7435010553819105,
          "exact": 0,
          "eos": 144,
          "edits": 2037
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511203_contrast_nuisance",
      "epoch": 12,
      "checkpoint": "f2d4d4b86040d8292dea807466c13f5ad514e41c6692024850a1c19db7121018",
      "wer": 5.1810639336261595,
      "cer": 4.856624019810153,
      "chrfpp": 5.720046240527591,
      "bleu4": 0.054215903400567846,
      "exact": 0,
      "eos": 16,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5,
      "wins": 0,
      "ties": 144,
      "margin": 0,
      "controls": {
        "zero": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "static": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "shuffle": {
          "wer": 5.375305026842362,
          "cer": 5.0575319851423854,
          "chrfpp": 5.704895273940576,
          "bleu4": 0.08685553247863685,
          "exact": 0,
          "eos": 11,
          "edits": 11014
        },
        "mask_shuffle": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "reverse": {
          "wer": 5.243045387994144,
          "cer": 4.9257944696657034,
          "chrfpp": 5.7012511315981245,
          "bleu4": 0.08962312413922789,
          "exact": 0,
          "eos": 14,
          "edits": 10743
        },
        "wrong_source": {
          "wer": 5.1810639336261595,
          "cer": 4.856624019810153,
          "chrfpp": 5.720046240527591,
          "bleu4": 0.054215903400567846,
          "exact": 0,
          "eos": 16,
          "edits": 10616
        },
        "blank": {
          "wer": 0.984382625671059,
          "cer": 0.8948411060668593,
          "chrfpp": 4.246730297652922,
          "bleu4": 0.04294633984937344,
          "exact": 0,
          "eos": 144,
          "edits": 2017
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    },
    {
      "model": "511204_contrast_nuisance",
      "epoch": 11,
      "checkpoint": "b2ac1505b55eb0ffbe5a129a7ac097ad36337a593c021c15024c549ca85afb72",
      "wer": 0.9834065397755003,
      "cer": 0.8389599669830788,
      "chrfpp": 6.626298778314996,
      "bleu4": 0.06090780589125656,
      "exact": 0,
      "eos": 144,
      "coverage": 1,
      "abstentions": 0,
      "rank": 0.5,
      "wins": 0,
      "ties": 144,
      "margin": 0,
      "controls": {
        "zero": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "static": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "shuffle": {
          "wer": 0.9873108833577355,
          "cer": 0.8493602971522906,
          "chrfpp": 5.941002284195591,
          "bleu4": 0.06033686591783305,
          "exact": 0,
          "eos": 144,
          "edits": 2023
        },
        "mask_shuffle": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "reverse": {
          "wer": 0.9931673987310884,
          "cer": 0.8638052001650846,
          "chrfpp": 5.390810056189353,
          "bleu4": 0.057599344899065597,
          "exact": 0,
          "eos": 144,
          "edits": 2035
        },
        "wrong_source": {
          "wer": 0.9834065397755003,
          "cer": 0.8389599669830788,
          "chrfpp": 6.626298778314996,
          "bleu4": 0.06090780589125656,
          "exact": 0,
          "eos": 144,
          "edits": 2015
        },
        "blank": {
          "wer": 0.9941434846266471,
          "cer": 0.9026826248452332,
          "chrfpp": 4.016169683599025,
          "bleu4": 0.7435010553819105,
          "exact": 0,
          "eos": 144,
          "edits": 2037
        }
      },
      "wer_beats_all": false,
      "chrf_beats_all": false
    }
  ],
  "contrasts": [
    {
      "model": "511203_contrast_relation",
      "delta_wins": -5,
      "delta_rank": -0.03472222222222221,
      "delta_margin": 0.026089775065581005,
      "delta_wer": -0.29087359687652503,
      "delta_chrf": 0.024940978923349455,
      "delta_eos": 2
    },
    {
      "model": "511204_contrast_relation",
      "delta_wins": 0,
      "delta_rank": 0,
      "delta_margin": 0.029097578591770597,
      "delta_wer": -0.10004880429477803,
      "delta_chrf": -1.4932286295935011,
      "delta_eos": 0
    },
    {
      "model": "511203_contrast_raw",
      "delta_wins": -5,
      "delta_rank": -0.03472222222222221,
      "delta_margin": 0.028766065835952755,
      "delta_wer": -0.13714006832601267,
      "delta_chrf": -0.2435384185238778,
      "delta_eos": -6
    },
    {
      "model": "511204_contrast_raw",
      "delta_wins": -7,
      "delta_rank": -0.04861111111111116,
      "delta_margin": 0.00634402698940701,
      "delta_wer": 0.2986822840409957,
      "delta_chrf": -1.196331903706925,
      "delta_eos": -8
    },
    {
      "model": "511203_contrast_nuisance",
      "delta_wins": 0,
      "delta_rank": 0,
      "delta_margin": 0,
      "delta_wer": 0,
      "delta_chrf": 0,
      "delta_eos": 0
    },
    {
      "model": "511204_contrast_nuisance",
      "delta_wins": 0,
      "delta_rank": 0,
      "delta_margin": 0,
      "delta_wer": 0,
      "delta_chrf": 0,
      "delta_eos": 0
    }
  ],
  "baseline": [
    {
      "model": "t42_visual",
      "clips": 144,
      "exact": 0,
      "word_edits": 2033,
      "ref_words": 2049,
      "wer": 0.9921913128355295,
      "character_edits": 11268,
      "ref_characters": 12115,
      "cer": 0.9300866694180767,
      "chrfpp": 2.0494275937828568,
      "bleu4": 0,
      "bleu_counts": [
        27,
        0,
        0,
        0
      ],
      "bleu_totals": [
        412,
        268,
        124,
        0
      ],
      "distinct_predictions": 2,
      "eos": 124,
      "coverage": 1,
      "abstentions": 0,
      "scope": "Historical CAL free generation, original references; not a blind bank, TEST or new-signer claim.",
      "macro_recording_wer": 0.9911384191140787,
      "exact_precision_conditional": 0
    },
    {
      "model": "t42_language",
      "clips": 144,
      "exact": 0,
      "word_edits": 2046,
      "ref_words": 2049,
      "wer": 0.9985358711566618,
      "character_edits": 11140,
      "ref_characters": 12115,
      "cer": 0.9195212546430045,
      "chrfpp": 2.2368540746934236,
      "bleu4": 0,
      "bleu_counts": [
        14,
        0,
        0,
        0
      ],
      "bleu_totals": [
        432,
        288,
        144,
        0
      ],
      "distinct_predictions": 1,
      "eos": 144,
      "coverage": 1,
      "abstentions": 0,
      "scope": "Historical CAL free generation, original references; not a blind bank, TEST or new-signer claim.",
      "macro_recording_wer": 0.9977939198278181,
      "exact_precision_conditional": 0
    }
  ],
  "summary": {
    "visual_models": 8,
    "visual_wer_beats_all": [],
    "visual_chrf_beats_all": [
      "511203_ce_raw"
    ],
    "visual_both_beats_all": []
  }
}
```
