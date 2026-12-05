"""Aggregate development-only diagnostic for the single pinned Educ.ar work.

Python 3.11+, numpy, ffmpeg/ffprobe, tesseract with the pinned spa.traineddata.
Pass --private-frames/--private-cues only for temporary local comparison with audio.
No publication of the private intermediates or source content.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LANDING = "https://www.educ.ar/recursos/154655/juanito-y-la-luna-en-lsa"
VIDEO_SHA = "ca32d4d374b581e2c6d86ef74d8be965bf89375d707e39c84890b8978b4dc171"
TESS_SHA = "6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464"
TESS_SOURCE = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/spa.traineddata"
STORY_AUTHOR = "Graciela Montes"
PAGE_AUTHOR = "Ministerio de Educación de la Nación"
LICENSE = "Creative Commons: Atribución – No Comercial – Compartir Igual (by-nc-sa)"
BIN_S = 0.5


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def binary(args):
    return subprocess.check_output(args, stderr=subprocess.PIPE)


def download(url, target, cap):
    req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=45) as source, target.open("xb") as out:
        while block := source.read(262144):
            if out.tell() + len(block) > cap:
                raise ValueError("download exceeds configured cap")
            out.write(block)


def landmarks_page(html):
    page = html.read_text(encoding="utf-8")
    if any(s not in page for s in (STORY_AUTHOR, PAGE_AUTHOR, LICENSE, "Juanito y la luna en LSA")):
        raise ValueError("Educ.ar metadata no longer matches cited version")
    media = re.search(r'<source src="([^"]+)" type="video/mp4"', page).group(1)
    link = re.search(r"window.location='(https://educar[.]arsat[.]com[.]ar/descarga/[^']+[.]mp4)'", page).group(1)
    if not media.startswith("https://educar.arsat.com.ar/educar/") or not media.endswith(".mp4"):
        raise ValueError("unexpected media source")
    return {"page": LANDING, "page_sha256":digest(html),"source":media,"download_link":link,
            "title":"Juanito y la luna en LSA","story_author":STORY_AUTHOR,"page_author":PAGE_AUTHOR,
            "page_license":LICENSE,"license_version":"no indicada en la ficha",
            "declared_tracks":"interpretación en LSA, voz en off y subtítulos en español"}


def timestamps(video):
    pts = json.loads(binary(["ffprobe","-v","error","-select_streams","v:0","-show_frames",
                             "-show_entries","frame=best_effort_timestamp_time","-of","json",str(video)]))
    first = float(pts["frames"][0]["best_effort_timestamp_time"])
    selected = {}
    for f in pts["frames"]:
        t = float(f["best_effort_timestamp_time"]) - first
        selected.setdefault(math.floor(t/BIN_S + 1e-8),round(t,6))
    if list(selected) != list(range(len(selected))):
        raise ValueError("noncontiguous OCR grid")
    return list(selected.values()), len(pts["frames"])


def read_grid(video,width,height):
    top = round(height*.65)
    expected = width*(height-top)
    vf = (r"setpts=PTS-STARTPTS,select=isnan(prev_selected_t)+gt(floor(t*2)\,floor(prev_selected_t*2)),"
          f"crop={width}:{height-top}:0:{top},format=gray")
    cmd = ["ffmpeg","-nostdin","-loglevel","error","-i",str(video),"-map","0:v:0","-an",
           "-vf",vf,"-vsync","0","-threads","1","-f","rawvideo","-pix_fmt","gray","pipe:1"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as process:
        while frame := process.stdout.read(expected):
            if len(frame) != expected:
                raise ValueError("truncated video grid")
            yield frame
        if process.wait():
            raise ValueError("video decode failed")


def read_words(frame, width, height, trained):
    pgm = f"P5\n{width} {height}\n255\n".encode() + frame
    cmd = ["tesseract","stdin","stdout","--tessdata-dir",str(trained.parent),"-l","spa","--psm","6","-c","tessedit_create_tsv=1"]
    out = subprocess.run(cmd,input=pgm,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         check=True,timeout=30,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    accepted=[]
    confs=[]
    for row in csv.DictReader(io.StringIO(out.stdout.decode("utf-8")),delimiter="\t",quoting=csv.QUOTE_NONE):
        if row["level"]=="5" and float(row["conf"])>=60:
            words=re.findall(r"[^\W_]+",unicodedata.normalize("NFC",row["text"]).lower(),re.UNICODE)
            if words:
                accepted.extend(words)
                confs.append(float(row["conf"]))
    return {"text":" ".join(accepted),"tokens":len(accepted),"mean_confidence":float(np.mean(confs)) if confs else None}


def persistent(frames,duration):
    intervals=[]
    i=0
    while i<len(frames):
        j=i+1
        while j<len(frames) and frames[i]["text"]==frames[j]["text"]:
            j+=1
        if frames[i]["tokens"]>=2 and j-i>=2:
            intervals.append({"start":frames[i]["t_seconds"],
                              "end":min(duration,frames[j]["t_seconds"] if j<len(frames) else duration),
                              "text":frames[i]["text"],"grid_samples":j-i})
        i=j
    return intervals


def spread(x):
    return {"n":len(x),"p50":float(np.median(x)) if len(x) else None,
            "p95":float(np.percentile(x,95)) if len(x) else None}


def save_private(path,text):
    if path is None:
        return
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as out:
        out.write(text)


def audit(video, trained, source, private_frames=None, private_cues=None):
    if digest(video)!=VIDEO_SHA or digest(trained)!=TESS_SHA:
        raise ValueError("MP4 or Spanish model SHA-256 mismatch")
    meta = json.loads(binary(["ffprobe","-v","error","-show_entries",
        "stream=index,codec_name,codec_type,width,height,duration,start_time,avg_frame_rate,sample_rate,channels:format=duration,size",
        "-of","json",str(video)]))
    v = next(s for s in meta["streams"] if s["codec_type"]=="video")
    duration=float(v["duration"])
    width,height=v["width"],v["height"]
    crop_height=height-round(height*.65)
    times,decoded=timestamps(video)
    tic=time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        frames=list(pool.map(lambda b:read_words(b,width,crop_height,trained),read_grid(video,width,height)))
    wall=time.perf_counter()-tic
    if len(times)!=len(frames) or not frames:
        raise ValueError("timestamps and decoded samples differ")
    for t,f in zip(times,frames,strict=True):
        f["t_seconds"]=t
    intervals=persistent(frames,duration)
    save_private(private_frames,"".join(json.dumps(f,ensure_ascii=False)+"\n" for f in frames))
    save_private(private_cues,json.dumps(intervals,ensure_ascii=False))
    audio=np.frombuffer(binary(["ffmpeg","-nostdin","-loglevel","error","-i",str(video),"-map","0:a:0",
                           "-vn","-ac","1","-ar","16000","-f","s16le","pipe:1"]),dtype="<i2").astype(float)/32768
    # Data-dependent RMS is descriptive. A non-silent 0.5s bin can contain music, speech or noise.
    db=[]
    for i in range(len(frames)):
        part=audio[i*8000:(i+1)*8000]
        if not len(part): raise ValueError("audio shorter than frame grid")
        db.append(20*math.log10(max(float(np.sqrt(np.mean(part**2))),1e-8)))
    a=np.asarray(db)>-40
    o=np.asarray([f["tokens"]>=2 for f in frames])
    grid_n=len(frames)
    clean_durations=[round(s["end"]-s["start"],6) for s in intervals]
    return {"stage":"educ_obra","source":source,"mp4_sha256":VIDEO_SHA,"media":meta,
        "decoded_video_samples":decoded,"grid_samples":grid_n,"grid_rule":"first decoded frame of each 0.5s interval",
        "grid_first_pts":times[0],"grid_last_pts":times[-1],"ocr_bottom_fraction":0.35,
        "ocr_height_px":crop_height,"ocr_language":"spa","ocr_psm":6,"min_confidence":60,
        "tessdata_sha256":TESS_SHA,"tessdata_source":TESS_SOURCE,
        "ocr_nonempty_samples":sum(f["tokens"]>0 for f in frames),"ocr_two_plus_samples":int(o.sum()),
        "ocr_token_counts":spread([f["tokens"] for f in frames]),"stable_exact_cues":len(intervals),
        "cue_definition":"At least two normalized alphanumeric tokens, identical in two or more consecutive half-second cells; interval ends at next changed sample or end of video.",
        "stable_cue_duration_s":spread(clean_durations),"total_stable_cue_duration_s":sum(clean_durations),
        "stable_cue_grid_samples":sum(s["grid_samples"] for s in intervals),
        "audio_diagnostic":{"target_hz":16000,"downmix":"mono","pcm_samples":len(audio),"min_active_dbfs_exclusive":-40,
            "rms_dbfs":spread(db),"active_and_two_or_more_ocr":int(sum(a&o)),
            "active_and_less_than_two_ocr":int(sum(a&~o)),"inactive_and_two_or_more_ocr":int(sum(~a&o)),
            "inactive_and_less_than_two_ocr":int(sum(~a&~o))},
        "ocr_decode_wall_s":wall,"ocr_parallelism":3,
        "versions":{"tesseract":binary(["tesseract","--version"]).decode().splitlines()[0],
                    "ffmpeg":binary(["ffmpeg","-version"]).decode().splitlines()[0],"numpy":np.__version__},
        "limits":"Timed OCR proxies may include credits, logos and printed illustrations. First and last observed texts are grid approximations. Energy includes voice, music and noise. No signed proposition, alignment, signer generalization or translation score is established."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("html","video","trained","private-frames","private-cues","output"):
        parser.add_argument("--"+key,type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        html=args.html or root/"educ.html"
        if not args.html: download(LANDING,html,5_000_000)
        source=landmarks_page(html)
        video=args.video or root/"video.mp4"
        if not args.video:
            try:
                download(source["source"],video,400_000_000)
            except OSError:
                video.unlink(missing_ok=True)
                download(source["download_link"],video,400_000_000)
        trained=args.trained or root/"spa.traineddata"
        if not args.trained: download(TESS_SOURCE,trained,10_000_000)
        result=audit(video,trained,source,args.private_frames,args.private_cues)
        output=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
        if args.output: args.output.write_text(output,encoding="utf-8")
        else: print(output,end="")


if __name__=="__main__":
    main()
