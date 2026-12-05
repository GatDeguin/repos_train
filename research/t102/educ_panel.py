"""Single-work development study. Locally re-use ASR and broad-band OCR. Export aggregates only."""
import argparse
import json
import math
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    from educ_obra import VIDEO_SHA,TESS_SHA,binary,digest,persistent,read_words,save_private,timestamps
except ImportError:
    from t102_educ_obra import VIDEO_SHA,TESS_SHA,binary,digest,persistent,read_words,save_private,timestamps
try:
    from pipeline import tokens
except ImportError:
    from t102_pipeline import tokens


def read_panel(video, width, height):
    vf = r"setpts=PTS-STARTPTS,select=isnan(prev_selected_t)+gt(floor(t*2)\,floor(prev_selected_t*2)),format=gray"
    cmd = ["ffmpeg","-nostdin","-v","error","-i",str(video),"-map","0:v:0","-an","-vf",vf,
           "-vsync","0","-threads","1","-f","rawvideo","-pix_fmt","gray","pipe:1"]
    def box(x0,x1,y0,y1):
        return np.s_[round(height*y0):round(height*y1),round(width*x0):round(width*x1)]
    patch=box(.39,.46,.20,.35)
    roi=box(.39,.99,.845,.975)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        while raw:=p.stdout.read(width*height):
            image=np.frombuffer(raw,dtype=np.uint8).reshape(height,width)
            if np.mean(image[patch]<150) < .60:
                yield None,False
                continue
            sub=image[roi]
            invert=np.median(sub)<128
            yield ((255-sub) if invert else sub).copy(),bool(invert)
        if p.wait():
            raise ValueError("ffmpeg decode failed")


def scan(item, trained):
    gray, inv=item
    info={"panel":gray is not None,"inverted":inv}
    if gray is None:
        return dict(info,text="",tokens=0,mean_confidence=None)
    h,w=gray.shape
    return dict(info,**read_words(gray.tobytes(),w,h,trained))


def jacc(x,y):
    return len(x&y)/len(x|y) if x|y else 0.0


def windows(events, words, eligible, n_slots):
    ids=sorted({i//16 for i in eligible})
    cap={k:set() for k in ids}
    audio={k:set() for k in ids}
    for i in eligible:
        cap[i//16] |= tokens(events[i]["text"])
    for w in words:
        i=math.floor((w["start"]+w["end"]))  # (start+end)/2, converted to a 2 Hz cell index
        if i in eligible:
            audio[i//16] |= tokens(w["text"])
    left=[cap[k] for k in ids]
    right=[audio[k] for k in ids]
    def score(comp):
        return sum(jacc(x,y) for x,y in zip(left,comp,strict=True))/len(ids)
    assert n_slots>=len(eligible)>0 and len(ids)>=3
    perm=right[:]
    random.Random(102).shuffle(perm)
    observed=score(right)
    controls=[score(right[i:]+right[:i]) for i in range(1,len(ids))]
    return {"n":len(ids),"original_ids":ids,"with_2_content_ocr_tokens":sum(len(x)>=2 for x in left),
            "with_content_asr":sum(bool(y) for y in right),"observed":observed,
            "circular_shift":controls,"circular_max":max(controls),
            "rank_fraction_with_ties":(1+sum(s>=observed for s in controls))/len(ids),
            "reverse":score(right[::-1]),"shuffle_seed_102":score(perm),
            "constant_middle":score([right[len(ids)//2]]*len(ids)),"empty":score([set()]*len(ids)),
            "per_window":[jacc(x,y) for x,y in zip(left,right,strict=True)]}


def tagged(cues, words):
    counts={"n":len(cues),"ge2_shared_content_types":0,"jaccard_ge_015":0,"either":0,
            "no_asr_content":0,"duration_s":0.0,"corroborated_duration_s":0.0}
    annotated=[]
    for cue in cues:
        tw=tokens(cue["text"])
        aw=set().union(*(tokens(w["text"]) for w in words if cue["start"] <= (w["start"]+w["end"])/2 < cue["end"]))
        both=len(tw&aw)>=2
        j=jacc(tw,aw)
        pas=j>=.15
        counts["ge2_shared_content_types"]+=both
        counts["jaccard_ge_015"]+=pas
        counts["either"]+=both or pas
        counts["no_asr_content"]+=not aw
        duration=cue["end"]-cue["start"]
        counts["duration_s"]+=duration
        if both or pas: counts["corroborated_duration_s"]+=duration
        annotated.append(dict(cue,asr_shared_types=len(tw&aw),asr_jaccard=j,asr_supported=both or pas))
    return counts,annotated


def run(args):
    assert digest(args.video)==VIDEO_SHA and digest(args.trained)==TESS_SHA
    prior=json.loads(args.asr_summary.read_text())
    assert prior["media_sha256"]==VIDEO_SHA
    broad=[json.loads(line) for line in args.wide.read_text().splitlines()]
    words=json.loads(args.asr.read_text())
    assert len(words)==prior["timed_words"]
    times,n_video=timestamps(args.video)
    assert [b["t_seconds"] for b in broad]==times
    fmt=json.loads(binary(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
                   "stream=width,height,duration","-of","json",str(args.video)]))["streams"][0]
    duration=float(fmt["duration"])
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as p:
        panel=list(p.map(lambda f:scan(f,args.trained),read_panel(args.video,fmt["width"],fmt["height"])))
    elapsed=time.monotonic()-started
    for t,f in zip(times,panel,strict=True):
        f["t_seconds"]=t
    eligible={i for i,v in enumerate(panel) if v["panel"]}
    wide=[f if i in eligible else dict(f,text="",tokens=0,mean_confidence=None) for i,f in enumerate(broad)]
    out={"pinned_media_sha256":VIDEO_SHA,"width":fmt["width"],"height":fmt["height"],
         "video_frames":n_video,"grid_samples":len(panel),"eligible_panel":len(eligible),
         "inverted":sum(x["inverted"] for x in panel),"seconds":duration,
         "protocol":{"ocr_roi_xyxy":[.39,.845,.99,.975],"gate_xyxy":[.39,.20,.46,.35],
             "gate_rule":"at least 60 percent of pixels in patch strictly below luma 150",
             "invert_rule":"median of native grayscale OCR ROI below 128",
             "psm":6,"ocr_conf_min":60,"sampling_hz":2,"window_seconds":8,
             "eligibility":"Windows with >=1 panel-present frame, only gated 0.5s cells for OCR and ASR word midpoint",
             "cues":"two or more unchanged alphanumeric tokens in two or more consecutive frames. Numeric frame timestamps; end equals next sampled timestamp or source duration; non-panel frames break runs.",
             "asr_match":"Two shared distinct content tokens or Jaccard >=0.15 in same interval; no padding. Windows and cues both use original T102 Spanish content tokenizer.",
             "timed_asr_words":len(words),"asr_model":prior["model"],"asr_revision":prior["revision"],
             "ocr_model_sha256":TESS_SHA},"elapsed_decode_ocr_s":elapsed,"arms":{},
         "limits":"Crop chosen after visual inspection of this development work. Text and voice are two Spanish channels from the same edit. OCR/ASR agreement supplies reference candidates, not independent proof of signed facts; non-overlapping window controls are not independent recordings."}
    for arm,events in (("panel_subtitle",panel),("broad_same_cells",wide)):
        cues=persistent(events,duration)
        stats,annotated=tagged(cues,words)
        out["arms"][arm]={"eligible_nonempty":sum(bool(x["tokens"]) for x in events),
                         "eligible_ge2":sum(x["tokens"]>=2 for x in events),"windows":windows(events,words,eligible,len(events)),
                         "cues":stats}
        if arm=="panel_subtitle":
            save_private(args.private_cues,json.dumps(annotated,ensure_ascii=False))
    save_private(args.private_frames,"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in panel))
    wide_s=out["arms"]["broad_same_cells"]["windows"]
    thin_s=out["arms"]["panel_subtitle"]["windows"]
    deltas=[a-b for a,b in zip(thin_s["per_window"],wide_s["per_window"],strict=True)]
    out["paired"]={"mean_jaccard_change":float(np.mean(deltas)),"windows_gained":sum(d>0 for d in deltas),
                   "windows_lost":sum(d<0 for d in deltas),"windows_tied":sum(d==0 for d in deltas)}
    args.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    argp=argparse.ArgumentParser(description=__doc__)
    for k in ("video","trained","wide","asr","asr-summary","private-cues","private-frames","output"):
        argp.add_argument("--"+k,type=Path,required=True)
    run(argp.parse_args())
