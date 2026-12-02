#!/usr/bin/env python3
"""Pinned, on-demand LSA data access. Python 3.11–3.14, stdlib only."""
from __future__ import annotations
import argparse, collections, csv, hashlib, io, json, pathlib, random, re, shutil, sys, time, unicodedata, urllib.parse, urllib.request, zipfile
from contextlib import nullcontext

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAT = ROOT / "docs" / "catalog"
SOURCE = json.loads((CAT / "sources.json").read_text(encoding="utf-8"))
MAX_BYTES = 256 * 1024 * 1024
SPLITS = ("train", "dev", "test")
ID = re.compile(r"[A-Za-z0-9_.-]{1,180}\Z")

def norm(x):
    return "".join(c for c in unicodedata.normalize("NFD", str(x)) if not unicodedata.combining(c)).casefold()

def safe_id(i):
    if not isinstance(i, str) or not ID.fullmatch(i) or i in (".",".."):
        raise ValueError("invalid sample id: " + repr(i))
    return i

def get(url, limit=MAX_BYTES):
    # URL is built only from the pinned source contract and validated paths.
    if not url.startswith("https://"):
        raise ValueError("HTTPS required")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent":"repos_train/1.0 (research data access)"})
            with urllib.request.urlopen(req, timeout=45) as r:
                if not r.geturl().startswith("https://"):
                    raise ValueError("unsafe redirect")
                if int(r.headers.get("Content-Length") or 0) > limit:
                    raise ValueError("response too large")
                data = r.read(limit + 1)
            if not data or len(data) > limit:
                raise ValueError("empty or oversized response")
            return data
        except (OSError, TimeoutError):
            if attempt == 2: raise
            time.sleep(1 + attempt)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def git_blob(b):
    return hashlib.sha1(("blob %d\0" % len(b)).encode("ascii") + b).hexdigest()

def split64(s):
    return "train" if s <= 6 else "dev" if s <= 8 else "test"

def read64():
    c = json.loads((CAT / "lsa64.json").read_text(encoding="utf-8"))
    assert c["revision"] == SOURCE["lsa64"]["revision"]
    names = {x["id"]: x for x in c["classes"]}
    rows = []
    for i, cl, s, rep, frames, size, sha in c["rows"]:
        safe_id(i)
        if i != f"{cl:03d}_{s:03d}_{rep:03d}" or not 1 <= cl <= 64 or not 1 <= s <= 10 or not 1 <= rep <= 5:
            raise ValueError("invalid LSA64 id")
        if not re.fullmatch("[a-f0-9]{40}", sha) or size < 128 or frames < 1:
            raise ValueError("invalid LSA64 metadata")
        rows.append(dict(dataset="lsa64", id=i, split=split64(s), class_id=cl, signer=s, repetition=rep,
            text=names[cl]["es"], source_label=names[cl]["en"], n_frames=frames, pose_bytes=size,
            pose_git_sha1=sha, pose_url=SOURCE["lsa64"]["pose_base"]+i+".npy",
            video_archive=SOURCE["lsa64"]["raw_archive"], revision=c["revision"]))
    validate(rows, "lsa64")
    return rows

def url_t(path, kind):
    if not isinstance(path, str) or not re.fullmatch(r"poses/\d+/[^/\\]+\.pose" if kind=="pose" else r"videos/\d+/[^/\\]+\.mp4", path) or ".." in path:
        raise ValueError("invalid GloSL path: " + repr(path))
    return SOURCE["lsat"]["base"] + "/".join(urllib.parse.quote(x,safe="") for x in path.split("/"))

def read_t(data=None):
    data = get(SOURCE["lsat"]["annotations"], 24*1024*1024) if data is None else data
    rd = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    required = {"id","split","text","pose_file","video_file"}
    if not required <= set(rd.fieldnames or ()):
        raise ValueError("unexpected annotation schema")
    rows = []
    for r in rd:
        i=safe_id(r["id"])
        rows.append(dict(dataset="lsat", id=i, split=r["split"], text=r["text"],
             signer=r.get("signer",""), video_ref=r.get("video_ref",""), start=r.get("start",""),
             end=r.get("end",""), fps=r.get("fps",""), n_frames=r.get("n_frames",""),
             pose_file=r["pose_file"],video_file=r["video_file"],pose_url=url_t(r["pose_file"],"pose"),
             video_url=url_t(r["video_file"],"video"),revision=SOURCE["lsat"]["revision"]))
    validate(rows,"lsat")
    return rows

def validate(rows,dataset):
    n=SOURCE[dataset]["expected"]; counts=dict(collections.Counter(r["split"] for r in rows))
    if len(rows)!=n or len({r["id"] for r in rows})!=n or counts!=SOURCE[dataset]["split"]:
        raise ValueError(f"{dataset} coverage mismatch: {len(rows)} {counts}")
    if dataset=="lsa64":
        if len({(r["class_id"],r["signer"],r["repetition"]) for r in rows})!=n: raise ValueError("duplicate LSA64 triple")
    else:
        if len({r["pose_file"] for r in rows})!=n or len({r["video_file"] for r in rows})!=n: raise ValueError("duplicate GloSL file")
        # Episode separation is a property declared by the pinned GloSL split;
        # video_ref may not encode the exact episode grouping; report rather than invent it.
    return counts

def build_catalog():
    rows64=read64(); data=get(SOURCE["lsat"]["annotations"],24*1024*1024); rt=read_t(data)
    fields=("id","split","signer","video_ref","start","end","fps","n_frames","pose_file","video_file")
    result=dict(schema=1,revision=SOURCE["lsat"]["revision"],source_annotation_sha256=digest(data),
        rows=[{k:r[k] for k in fields} for r in rt])
    path=CAT/"lsat.json"; path.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    # Compact deterministic shards for connector/agent access; do not duplicate subtitles.
    shardroot=CAT/"shards"
    if shardroot.exists():shutil.rmtree(shardroot)
    shardroot.mkdir()
    shard_index={"schema":1,"revision":SOURCE["lsat"]["revision"],"chunk_size":128,"datasets":{}}
    for dataset, records, cols in (
        ("lsa64",rows64,("id","split","class_id","signer","repetition","text","n_frames","pose_bytes","pose_git_sha1","pose_url")),
        ("lsat",rt,fields)):
        entries=[]
        for sp in SPLITS:
            selected=sorted((r for r in records if r["split"]==sp),key=lambda x:x["id"])
            for offset in range(0,len(selected),128):
                chunk=[{k:r[k] for k in cols} for r in selected[offset:offset+128]]
                fn=f"{dataset}-{sp}-{offset//128:03d}.json"
                data_bytes=json.dumps({"dataset":dataset,"split":sp,"revision":SOURCE[dataset]["revision"],"rows":chunk},ensure_ascii=False,separators=(",",":")).encode("utf-8")
                (shardroot/fn).write_bytes(data_bytes)
                entries.append({"split":sp,"count":len(chunk),"first_id":chunk[0]["id"],"last_id":chunk[-1]["id"],"path":"shards/"+fn,"sha256":digest(data_bytes)})
        if sum(e["count"] for e in entries)!=len(records):raise ValueError("shard coverage")
        shard_index["datasets"][dataset]=entries
    (CAT/"shard-index.json").write_text(json.dumps(shard_index,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    summary=dict(lsa64={"count":len(rows64),"splits":validate(rows64,"lsa64"),"declared_pose_bytes":sum(r["pose_bytes"] for r in rows64)},
        lsat={"count":len(rt),"splits":validate(rt,"lsat"),"annotations_sha256":digest(data),"nonempty_text":sum(bool(r["text"].strip()) for r in rt)})
    (CAT/"audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def select(rows, split, limit, seed=None, ids=None, query="", signer=None, all_rows=False):
    if split not in SPLITS: raise ValueError("one explicit split required")
    r=[x for x in rows if x["split"]==split and (signer is None or str(x.get("signer"))==str(signer))
        and (not query or norm(query) in norm(" ".join(str(x.get(k,"")) for k in ("id","text","source_label","video_ref"))))]
    if ids:
        ids=[safe_id(i) for i in ids]
        if len(set(ids))!=len(ids):raise ValueError("duplicate requested id")
        by={x["id"]:x for x in r}
        missing=set(ids)-by.keys()
        if missing: raise ValueError("IDs absent from selected split/filters: "+str(sorted(missing)[:10]))
        r=[by[i] for i in ids]
        if not all_rows and len(r)>limit:raise ValueError("requested IDs exceed limit")
    elif seed is not None:
        random.Random(seed).shuffle(r)
    return r if all_rows else r[:limit]

def load_rows(d):
    return read64() if d=="lsa64" else read_t()

def zip_index(z):
    result={}
    for i in z.infolist():
        p=pathlib.PurePosixPath(i.filename)
        if p.suffix.lower() not in (".mp4",".avi",".mov",".m4v") or not re.fullmatch(r"\d{3}_\d{3}_\d{3}",p.stem):continue
        if p.stem in result:raise ValueError("duplicate raw video: "+p.stem)
        if not 0 < i.file_size <= MAX_BYTES:raise ValueError("oversized video: "+p.stem)
        result[p.stem]=i
    return result

def read_cached(path, check):
    if not path.is_file():return None
    b=path.read_bytes()
    side=path.with_suffix(path.suffix+".sha256")
    if not side.is_file() or side.read_text(encoding="utf-8").strip()!=digest(b):
        raise ValueError("cache integrity mismatch; remove corrupted file: "+str(path))
    check(b)
    return b

def save(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".part");temp.write_bytes(b);temp.replace(path)
    side=path.with_suffix(path.suffix+".sha256");tmp=side.with_suffix(side.suffix+".part")
    tmp.write_text(digest(b)+"\n",encoding="utf-8");tmp.replace(side)

def check_data(row,kind,b):
    if not b or len(b)>MAX_BYTES or b[:20].lstrip().startswith((b"<",b"<!DOCTYPE",b"{")):
        raise ValueError("unexpected binary response")
    if row["dataset"]=="lsa64" and kind=="pose":
        if not b.startswith(b"\x93NUMPY") or len(b)!=row["pose_bytes"] or git_blob(b)!=row["pose_git_sha1"]:
            raise ValueError("NPY Git integrity mismatch: "+row["id"])
    if kind=="video" and row["dataset"]=="lsat" and b[4:8]!=b"ftyp":
        raise ValueError("expected MP4")
    # .pose is preserved raw; a pose-format decoder is needed to validate its semantic layout.

def fetch_rows(rows,kind,out,lsa64_zip=None):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    use_zip=any(r["dataset"]=="lsa64" for r in rows) and kind in ("video","both")
    if use_zip and not lsa64_zip:raise ValueError("LSA64 RGB requires --lsa64-zip, download official archive first")
    results=[];errors=[]
    with (zipfile.ZipFile(lsa64_zip) if use_zip else nullcontext(None)) as z:
        idx=zip_index(z) if z else {}
        for row in rows:
            item=dict(row); item["files"]={}
            try:
                for k in ("pose","video") if kind=="both" else (kind,):
                    suffix=(".npy" if row["dataset"]=="lsa64" else ".pose") if k=="pose" else (pathlib.PurePosixPath(idx[row["id"]].filename).suffix.lower() if use_zip else ".mp4")
                    # revision + dataset + split => no accidental overwrite or cross-partition mixing
                    path=out/row["dataset"]/row["revision"][:12]/row["split"]/k/(row["id"]+suffix)
                    check=lambda b:check_data(row,k,b)
                    b=read_cached(path,check)
                    if b is None:
                        b=z.read(idx[row["id"]]) if k=="video" and use_zip else get(row[k+"_url"])
                        check(b);save(path,b)
                    item["files"][k]={"path":path.relative_to(out).as_posix(),"bytes":len(b),"sha256":digest(b)}
                results.append(item); print(f"OK {row['dataset']} {row['id']}",file=sys.stderr)
            except (OSError,ValueError,KeyError,zipfile.BadZipFile) as e:
                errors.append({"id":row["id"],"error":str(e)});print("ERROR",row["id"],str(e),file=sys.stderr)
    # Manifest is a selection result, not a complete corpus. Exclude partial failed rows.
    (out/"manifest.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in results),encoding="utf-8")
    (out/"errors.json").write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"SOURCE_NOTICE.txt").write_text("\n\n".join(SOURCE[d]["official"]+"\n"+SOURCE[d]["license_note"] for d in sorted({r["dataset"] for r in rows}))+"\nRonchetti et al., CACIC 2016; Dal Bianco et al., IBERAMIA 2022, DOI 10.1007/978-3-031-22419-5_25.\n",encoding="utf-8")
    print(json.dumps({"requested":len(rows),"complete":len(results),"failed":len(errors)}))
    if errors:raise SystemExit(2)
    return results

def run_batch(request,out):
    req=json.loads(pathlib.Path(request).read_text(encoding="utf-8"))
    allowed={"dataset","split","kind","limit","ids","query","seed","signer"}
    if not isinstance(req,dict) or set(req)-allowed: raise ValueError("unexpected request fields")
    d=req.get("dataset");sp=req.get("split");limit=req.get("limit",32);kind=req.get("kind","pose")
    if d not in ("lsa64","lsat") or sp not in SPLITS or kind!="pose" or type(limit)!=int or not 1<=limit<=128:
        raise ValueError("CI requests: explicit split, poses only, 1–128 clips")
    ids=req.get("ids")
    if ids is not None and (not isinstance(ids,list) or not ids or len(ids)>limit):raise ValueError("bad ID list")
    rows=select(load_rows(d),sp,limit,req.get("seed"),ids,req.get("query",""),req.get("signer"))
    if not rows:raise ValueError("empty selection")
    fetch_rows(rows,kind,out)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("build-catalog")
    b=sub.add_parser("batch");b.add_argument("--request",default=str(ROOT/"requests"/"batch.json"));b.add_argument("--out",default="cache")
    for a in ("list","fetch"):
        q=sub.add_parser(a);q.add_argument("--dataset",required=True,choices=["lsa64","lsat"]);q.add_argument("--split",choices=SPLITS,default="train")
        q.add_argument("--limit",type=int,default=32);q.add_argument("--all",action="store_true");q.add_argument("--ids",help="comma-separated sample IDs");q.add_argument("--seed",type=int);q.add_argument("--query",default="");q.add_argument("--signer")
        if a=="fetch":q.add_argument("--kind",choices=["pose","video","both"],default="pose");q.add_argument("--out",default="cache");q.add_argument("--lsa64-zip")
    a=p.parse_args()
    if a.action=="build-catalog":build_catalog();return
    if a.action=="batch":run_batch(a.request,a.out);return
    if a.limit<1 or (a.limit>128 and not a.all):p.error("--limit must be 1–128; use --all explicitly for full split")
    rows=select(load_rows(a.dataset),a.split,a.limit,a.seed,a.ids.split(",") if a.ids else None,a.query,a.signer,a.all)
    if not rows:raise SystemExit("No samples match")
    if a.action=="list":
        for r in rows:print(json.dumps(r,ensure_ascii=True))
    else:fetch_rows(rows,a.kind,a.out,a.lsa64_zip)

if __name__=="__main__":
    main()
