"""T104 development-only extraction; do not log source pixels, OCR text, or points."""
import hashlib, html, json, math, os, re, subprocess, tempfile, time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import urllib.request
import numpy as np
import cv2
import mediapipe as mp

P = json.loads(Path("research/T104_PROTOCOL.json").read_text())
HOSTS = {"www.educ.ar", "educ.ar", "educar.arsat.com.ar"}
MAX_BYTES = P["method"]["maximum_download_bytes_per_work"]
MAX_S = P["method"]["maximum_seconds_per_development_work"]
W, H = 960, 540

def approved(url):
    p = urlsplit(url)
    return p.scheme == "https" and p.hostname in HOSTS and not p.username and not p.password and p.port in (None,443)

class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not approved(newurl):
            raise ValueError("unapproved redirect")
        return super().redirect_request(req,fp,code,msg,headers,newurl)

OPENER = urllib.request.build_opener(Redirect())

def get(url, path, cap, seconds):
    if not approved(url):
        raise ValueError("unapproved source")
    start=time.monotonic()
    h=hashlib.sha256()
    n=0
    with OPENER.open(urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"}), timeout=25) as src, path.open("xb") as out:
        while True:
            if time.monotonic()-start>seconds: raise TimeoutError("download wall time")
            b=src.read(256*1024)
            if not b: break
            n+=len(b)
            if n>cap: raise ValueError("download cap")
            h.update(b);out.write(b)
    return {"bytes":n,"sha256":h.hexdigest()}

class Media(HTMLParser):
    def __init__(self, base):
        super().__init__(); self.base=base; self.video=[];self.tracks=0;self.iframes=0
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if tag=="track": self.tracks+=1
        if tag=="iframe": self.iframes+=1
        if tag in ("source","video") and a.get("src"):
            u=urljoin(self.base,a["src"])
            if approved(u) and urlsplit(u).path.lower().endswith(".mp4"):
                self.video.append(u)

def extract_url(page, url):
    m=Media(url);m.feed(page)
    if not m.video:
        for u in re.findall(r'https://educar\.arsat\.com\.ar/(?:educar|descarga)/[^\'"<>\s]+?\.mp4',html.unescape(page)):
            if approved(u):m.video.append(u)
    candidates=list(dict.fromkeys(m.video))
    return (candidates[0] if len(candidates)==1 else None), {"mp4_candidates":len(candidates),"html_tracks":m.tracks,"iframes":m.iframes}

def crop_for_pose(p, w, h):
    if p is None:return (0,0,w,h)
    ids=(0,11,12,13,14,15,16,19,20,23,24)
    good=[(p[i].x*w,p[i].y*h) for i in ids if p[i].visibility>=.55 and math.isfinite(p[i].x) and math.isfinite(p[i].y)]
    if len(good)<5 or min(p[11].visibility,p[12].visibility)<.55:return (0,0,w,h)
    shoulder=math.hypot((p[11].x-p[12].x)*w,(p[11].y-p[12].y)*h)
    if shoulder<8:return (0,0,w,h)
    xs,ys=zip(*good)
    margin=max(shoulder*.85,32)
    cx=(min(xs)+max(xs))/2; cy=(min(ys)+max(ys))/2
    cw=max(max(xs)-min(xs)+2*margin,w*.35)
    ch=max(max(ys)-min(ys)+2*margin,h*.45)
    # Equal aspect ratio to preserve shape; shift at image boundaries before clipping.
    cw=max(cw,ch*w/h);ch=cw*h/w
    cw=min(w,cw);ch=min(h,ch)
    x0=round(max(0,min(w-cw,cx-cw/2)));y0=round(max(0,min(h-ch,cy-ch/2)))
    x1=min(w,x0+round(cw));y1=min(h,y0+round(ch))
    if (x1-x0)*(y1-y0)>w*h*.92:return (0,0,w,h)
    return x0,y0,x1,y1

def presence(r):
    l=r.left_hand_landmarks is not None;rr=r.right_hand_landmarks is not None
    return np.array([l,rr,l or rr,l and rr,r.face_landmarks is not None,r.pose_landmarks is not None], dtype=int)
NAMES=("left","right","any_hand","both_hands","face","pose")

def quant(x):
    return {"n":len(x),"p50":float(np.percentile(x,50)) if x else None,"p95":float(np.percentile(x,95)) if x else None}

def scan(video):
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,start_time,duration","-of","json",str(video)],timeout=30))
    streams=info.get("streams",[])
    vids=[x for x in streams if x["codec_type"]=="video"]
    if len(vids)!=1:raise ValueError("ambiguous video stream")
    native_w=int(vids[0]["width"]);native_h=int(vids[0]["height"])
    w=min(W,native_w);h=round(w*native_h/native_w);h-=h%2
    if h<2 or h>1080:raise ValueError("unsupported geometry")
    cmd=["ffmpeg","-nostdin","-v","error","-threads","1","-i",str(video),"-map","0:v:0","-an","-sn","-t",str(MAX_S),"-vf",f"fps=2,scale={w}:{h}","-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
    tot=np.zeros((2,6),int);gain=np.zeros(6,int);loss=np.zeros(6,int)
    times=[[],[]];areas=[];sample=0;crop_used=0
    opts=dict(static_image_mode=True,model_complexity=1,smooth_landmarks=False,min_detection_confidence=.5,min_tracking_confidence=.5)
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    try:
        with mp.solutions.holistic.Holistic(**opts) as full,mp.solutions.holistic.Holistic(**opts) as crop:
            while True:
                b=proc.stdout.read(w*h*3)
                if not b:break
                if len(b)!=w*h*3:raise RuntimeError("short decoded frame")
                img=np.frombuffer(b,dtype=np.uint8).reshape(h,w,3)
                t=time.perf_counter();a=full.process(img);t1=time.perf_counter()
                box=crop_for_pose(a.pose_landmarks.landmark if a.pose_landmarks else None,w,h)
                x0,y0,x1,y1=box
                areas.append((x1-x0)*(y1-y0)/(w*h))
                if box==(0,0,w,h):
                    c=a
                else:
                    crop_used+=1
                    c=crop.process(cv2.resize(img[y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_LINEAR))
                t2=time.perf_counter()
                pa,pc=presence(a),presence(c)
                tot[0]+=pa;tot[1]+=pc;gain+=(pc>pa);loss+=(pa>pc)
                times[0].append((t1-t)*1000);times[1].append((t2-t)*1000)
                sample+=1
        if proc.wait(timeout=15)!=0:raise RuntimeError("ffmpeg failure")
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    if not sample:raise RuntimeError("empty video")
    assert np.array_equal(tot[1]-tot[0],gain-loss)
    return {"streams":streams,"duration":info.get("format",{}).get("duration"),"sampled_frames":sample,"sampling_hz":2,"crop_used":crop_used,"crop_fraction":quant(areas),"original":dict(zip(NAMES,map(int,tot[0]))),"candidate":dict(zip(NAMES,map(int,tot[1]))),"gained":dict(zip(NAMES,map(int,gain))),"lost":dict(zip(NAMES,map(int,loss))),"ms_full":quant(times[0]),"ms_full_plus_crop":quant(times[1]),"resolution":[w,h]}

def main():
    for src in P["development"]:
        row={"id":src["id"],"status":"failed"}
        try:
            with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as d:
                root=Path(d)
                page=root/"page.html"
                row["page"]=get(src["url"],page,5_000_000,55)
                text=page.read_text(encoding="utf-8",errors="replace")
                # Stop if the noncommercial/share-alike notice is no longer present.
                row["license_marker"]="by-nc-sa" in text.lower()
                if not row["license_marker"]:raise ValueError("license marker absent")
                u,meta=extract_url(text,src["url"]);row.update(meta)
                if not u:raise ValueError("unresolved or ambiguous direct MP4")
                video=root/"source.mp4";row["media"]=get(u,video,MAX_BYTES,120)
                row["scan"]=scan(video)
                row["status"]="ok"
        except Exception as e:
            row["error_type"]=type(e).__name__
            # Fixed validation errors are safe; never print raw URL, HTML, media, or exception trace.
            if isinstance(e,ValueError):row["reason"]=str(e)
        print("T104ROW "+json.dumps(row,sort_keys=True),flush=True)
    print("T104DONE "+json.dumps({"numpy":np.__version__,"opencv":cv2.__version__,"mediapipe":mp.__version__,"quarantined_media_opened":0,"semantic_samples_admitted":0}),flush=True)
if __name__=="__main__":main()
