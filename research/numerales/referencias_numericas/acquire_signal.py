"""Fetch checksum-locked public code and model assets for a local replay."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
import sys
files = {
'MateoRo2003-motor.js': ('https://raw.githubusercontent.com/MateoRo2003/LDS/e6a783e19db35205046c67c9b48411b31a2c7b4b/motor.js','da4d6746d455bfb047718d559e8dcf997cd4ff8374d3671019ff8d25b12b5e93'),
'MateoRo2003-numeros.json': ('https://raw.githubusercontent.com/MateoRo2003/LDS/e6a783e19db35205046c67c9b48411b31a2c7b4b/modelos/numeros.json','1bd62c9fce2ece57119b07738375a61a6efc333380a0a4be9a403db8b3a01a06'),
'hand_landmarker.task': ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task','fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'),
'pose_landmarker_lite.task': ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task','59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'),
}
if __name__ == '__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
    for name,(url,digest) in files.items():
        path=dest/name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:
            continue
        with urlopen(url,timeout=60) as r:
            data=r.read()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Hash mismatch: '+name)
        temp=dest/(name+'.part');temp.write_bytes(data);temp.replace(path)
