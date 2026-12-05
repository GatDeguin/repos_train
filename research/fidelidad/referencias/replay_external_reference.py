"""Rebuild all 29 Spanish reference intervals from two publisher downloads.

Requires Python with vosk==0.3.45, ffmpeg, Tesseract and pdftotext. Place this file next
to align_units.py and run: python replay_external_reference.py /path/to/private_work
Media, ASR words, OCR text and the reconstructed manifest stay in private_work.
The public result is a short byte-reproducibility receipt.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,urllib.request,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BOOK="https://www.educ.ar/recursos/adjuntos/descarga/4579/que-vas-a-llevar-de-pablo-bernasconi?disposition=inline"
VIDEO="https://educar.arsat.com.ar/descarga/educar/app/files/repositorio/video_streaming/54/66/39cb2900-3621-11eb-9b11-495d184f6d54/QuevasallevarenLSA_cuento.mp4"
FILES={
    "ref.pdf":(BOOK,"b73d01012c47b631f0b212f03b18f6685a4644a74967ab4ded4e6f5d93cdea21"),
    "video.mp4":(VIDEO,"a3479c14ececf52458929a0d79860e0d30056b79751076d35dc6a35b108ddc1d"),
    "spa.traineddata":("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/spa.traineddata","6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464"),
    "vosk.zip":("https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip","09b239888f633ef2f0b4e09736e3d9936acfd810bc65d53fad45261762c6511f")}
SHEET_RANGES={14:(75,82),16:(84,90),18:(92,105),20:(107,128),24:(132,140)}
PAGE_TIME={14:120,16:150,18:180,20:220,24:290}
BANK_HASH="11bdb30bc3dbc2fe36f9ee3e0d26dfdc6fd0062dd5a040b0c8e05f0c66c61328"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def acquire(destination,url,expected):
    if not destination.exists():
        part=destination.with_name(destination.name+".partial")
        with urllib.request.urlopen(url,timeout=120) as src,part.open("wb") as out:
            shutil.copyfileobj(src,out)
        if digest(part)!=expected:
            raise ValueError(f"Wrong publisher object: {destination.name}")
        part.replace(destination)
    if digest(destination)!=expected:
        raise ValueError(f"Wrong cached content: {destination.name}")

def references(root):
    # pdftotext -raw emits one line per line printed in the source book. Use
    # only the five candidate spreads, strip folio numbers and solitary greeting.
    pages=subprocess.check_output(["pdftotext","-q","-raw",str(root/"ref.pdf"),"-"]).decode().split("\f")
    evidence=[]
    for pn,(first,last) in SHEET_RANGES.items():
        lines=[s.strip() for s in pages[pn-1].splitlines() if s.strip() and not s.strip().isdecimal()]
        if pn!=24:
            lines=lines[1:]
        for line_id,line in zip(range(first,last+1),lines,strict=False):
            evidence.append({"line":line_id,"text":line})
        if len(lines)<last-first+1:
            raise ValueError(f"Insufficient PDF lines for sheet {pn}")
    (root/"publisher_pdf_lines_private.json").write_text(json.dumps(evidence,ensure_ascii=False))

def ocr(root,entry):
    page,t=entry
    png=subprocess.check_output(["ffmpeg","-v","error","-ss",str(t),"-i",str(root/"video.mp4"),"-frames:v","1",
        "-vf","crop=960:1080:960:0,format=gray","-threads","1","-f","image2pipe","-vcodec","png","-"])
    r=subprocess.run(["tesseract","stdin","stdout","--tessdata-dir",str(root),"-l","spa","--psm","11"],input=png,capture_output=True,check=True)
    (root/f"page_{page}_ocr_private.txt").write_bytes(r.stdout)

def transcribe(root):
    from vosk import Model,KaldiRecognizer,SetLogLevel
    SetLogLevel(-1)
    with zipfile.ZipFile(root/"vosk.zip") as archive:
        archive.extractall(root)
    model=Model(str(root/"vosk-model-small-es-0.42"));decoder=KaldiRecognizer(model,16000);decoder.SetWords(True)
    words=[]
    with subprocess.Popen(["ffmpeg","-v","error","-i",str(root/"video.mp4"),"-vn","-ac","1","-ar","16000","-f","s16le","-"],stdout=subprocess.PIPE) as pr:
        while data:=pr.stdout.read(16000):
            if decoder.AcceptWaveform(data):
                words+=json.loads(decoder.Result()).get("result",[])
        words+=json.loads(decoder.FinalResult()).get("result",[])
        if pr.wait()!=0:
            raise RuntimeError("audio decode failed")
    (root/"words_private.json").write_text(json.dumps(words,ensure_ascii=False))

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);args=p.parse_args()
    root=args.directory.resolve();root.mkdir(parents=True,exist_ok=True)
    for name,(url,h) in FILES.items():
        acquire(root/name,url,h)
    raw=root/"spa.traineddata"
    if not (root/"spanish.traineddata").exists():
        shutil.copyfile(raw,root/"spanish.traineddata")
    references(root)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda e:ocr(root,e),PAGE_TIME.items()))
    transcribe(root)
    align=Path(__file__).resolve().with_name("align_units.py")
    subprocess.run([sys.executable,str(align),str(root)],check=True)
    sha=digest(root/"units_private.json")
    if sha!=BANK_HASH:
        raise RuntimeError(f"Reference replay differs: {sha}")
    result={"reproduced_manifest_sha256":sha,"units":len(json.loads((root/"units_private.json").read_text())),
        "script_sha256":digest(Path(__file__)),"alignment_script_sha256":digest(align),
        "source_sha256":{name:h for name,(_,h) in FILES.items()},"source_url":{name:u for name,(u,_) in FILES.items()},
        "manual_choices_before_inference":"Five printed spreads, safe video intervals, utterance/list spans and narrator crop set during development. Replay performs all acquisition, OCR, speech recognition and interval reconstruction automatically.",
        "linguistic_limitation":"Reproduces editorial Spanish timing, without independent alignment or annotation of the corresponding signed facts."}
    (root/"reference_replay_receipt.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"units":result["units"],"sha256":sha}))
if __name__=="__main__":
    main()
