import argparse
from pathlib import Path
from extraer import extract
p=argparse.ArgumentParser();p.add_argument('media',type=Path);p.add_argument('poses',type=Path);a=p.parse_args()
for source,n in [('Cuaderno',6),('HandUp',2),('UNCuyo',2)]:
    dest=a.poses/source;dest.mkdir(exist_ok=True,parents=True)
    for i in range(n):
        file=next(x for x in (a.media/source).glob(str(i)+'.*') if x.suffix in ('.gif','.mp4'))
        extract(file,dest/(str(i)+'.npz'))
