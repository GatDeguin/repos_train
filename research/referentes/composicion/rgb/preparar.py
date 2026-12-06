"""Prepare the 20 study videos already obtained privately and retrieve the frozen encoder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import urllib.request

HERE=Path(__file__).resolve().parent
REV="ed25f3a31f01632728cabb09d1542f84ab7b0056"
FILES={"model.safetensors":"ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
       "config.json":"1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
       "preprocessor_config.json":"14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"}

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path,help="Contains fit/01.avi … and val/01.mp4 …")
    parser.add_argument("work",type=Path)
    args=parser.parse_args()
    model=args.work/"model";model.mkdir(exist_ok=True,parents=True)
    for name,h in FILES.items():
        dest=model/name
        if not dest.exists():
            data=urllib.request.urlopen(f"https://huggingface.co/facebook/dinov2-small/resolve/{REV}/{name}",timeout=90).read()
            assert sha256(data).hexdigest()==h
            dest.write_bytes(data)
        assert digest(dest)==h
    for n,row in enumerate(json.loads((HERE/"huellas_numerales.json").read_text()),1):
        a=args.source/"fit"/f"{n:02}.avi"; b=args.source/"val"/f"{n:02}.mp4"
        assert digest(a)==row["A_sha256"] and digest(b)==row["original_B_sha256"]
        root=args.work/"diccionario"; ar=root/"A"/f"num_{n:02}.avi"; br=root/"B"/f"num_{n:02}.mp4"
        ar.parent.mkdir(parents=True,exist_ok=True);br.parent.mkdir(parents=True,exist_ok=True)
        if not ar.exists(): ar.symlink_to(a.resolve())
        if not br.exists():
            subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-i",str(b),"-vf",
                            "crop=trunc(iw*0.46/2)*2:ih:trunc(iw*0.16/2)*2:0","-an","-threads","1",
                            "-c:v","libx264","-crf","16","-y",str(br)],check=True)
        assert digest(ar)==row["A_sha256"] and digest(br)==row["B_sha256"]

if __name__=="__main__":
    main()
